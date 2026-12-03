"""
Step 3 of the pipeline: build a hybrid retrieval index over the chunks.

BM25 (exact lexical) and dense embeddings (semantic) are run separately
and their rankings merged with reciprocal rank fusion. Scientific text
needs both: BM25 matches exact model names like "MiniRocket", dense
retrieval matches paraphrase like "channel-independent" to "per-variate".

Build:
    python index.py --data data --build
Try a query:
    python index.py --data data --query "does MiniRocket beat ROCKET on UEA"
"""

import argparse
import collections
import json
import os

import numpy as np

# Small and fast: this runs on a laptop, and the agent calls retrieval
# many times per question during evaluation.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# bge models were trained with this prefix on the query side only.
# Documents are embedded bare.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def mean_word_length(text):
    """Average characters per token. Over ~14 means word spacing was lost
    during PDF extraction, so the text cannot be tokenised or embedded
    usefully."""
    words = text.split()
    return sum(len(w) for w in words) / max(len(words), 1)


def keep_chunk(chunk):
    """Should this chunk be in the index?

    Three exclusions, each for a stated reason:
      - references: long, dense with method names, never the evidence for
        a claim. A query for "InceptionTime" would otherwise match fifty
        citation strings.
      - no word spacing: unmatchable by BM25 and meaningless to the
        embedder. Worse than absent, because it occupies a retrieval slot.
      - empty: nothing to match.
    """
    if chunk["section"] == "references":
        return False
    if mean_word_length(chunk["text"]) > 14:
        return False
    if len(chunk["text"].split()) < 5:
        return False
    return True


def load_chunks(data_dir):
    """Read chunks.json and apply the index filters."""
    with open(os.path.join(data_dir, "chunks.json")) as f:
        chunks = json.load(f)

    kept = [c for c in chunks if keep_chunk(c)]
    print(f"{len(chunks)} chunks -> {len(kept)} indexed "
          f"({len(chunks) - len(kept)} filtered out)")
    return kept


_MODEL = None


def get_model():
    """Load the embedding model once per process.

    The agent calls retrieval many times per question, and constructing a
    SentenceTransformer takes seconds -- without this cache, model
    loading dominates the evaluation runtime.
    """
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(EMBED_MODEL)
    return _MODEL


def embed(texts, batch_size=64):
    """Embed texts with the sentence-transformers model.

    Normalised vectors, so a dot product is cosine similarity.
    """
    return get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )


def build_index(data_dir):
    """Embed every indexed chunk and save the vectors alongside the
    chunk records they correspond to, in the same order."""
    chunks = load_chunks(data_dir)
    index_dir = os.path.join(data_dir, "index")
    os.makedirs(index_dir, exist_ok=True)

    vectors = embed([c["text"] for c in chunks])
    np.save(os.path.join(index_dir, "vectors.npy"), vectors)

    # Saved together so the row order of vectors.npy and the order of
    # these records can never drift apart.
    with open(os.path.join(index_dir, "chunks.json"), "w") as f:
        json.dump(chunks, f)

    print(f"indexed {len(chunks)} chunks, vectors {vectors.shape}")
    return chunks, vectors


def load_index(data_dir):
    """Load the saved index and rebuild BM25.

    BM25 is rebuilt rather than pickled: it takes a second on this corpus
    and a pickle would silently go stale against chunks.json.
    """
    from rank_bm25 import BM25Okapi

    index_dir = os.path.join(data_dir, "index")
    with open(os.path.join(index_dir, "chunks.json")) as f:
        chunks = json.load(f)
    vectors = np.load(os.path.join(index_dir, "vectors.npy"))

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    return {"chunks": chunks, "vectors": vectors, "bm25": bm25}


def tokenize(text):
    """Lowercase word split. Deliberately simple: no stemming, because
    stemming would damage model names like 'MiniRocket' and dataset
    names like 'PenDigits'."""
    return [t for t in text.lower().replace("/", " ").split() if t]


def bm25_ranking(index, query, depth=50):
    """Rank chunk positions by BM25 score, best first."""
    scores = index["bm25"].get_scores(tokenize(query))
    order = np.argsort(scores)[::-1][:depth]
    return [int(i) for i in order if scores[i] > 0]


def dense_ranking(index, query, depth=50):
    """Rank chunk positions by cosine similarity, best first."""
    q = get_model().encode(
        [QUERY_PREFIX + query], normalize_embeddings=True
    )[0]
    scores = index["vectors"] @ q
    order = np.argsort(scores)[::-1][:depth]
    return [int(i) for i in order]


def rrf_fuse(rankings, k=60):
    """Reciprocal rank fusion (Cormack et al., 2009).

    Each ranking contributes 1/(k + rank) to every document it ranks.
    Rank-based rather than score-based, so BM25 scores and cosine
    similarities -- which live on completely different scales -- need no
    normalisation to be combined. k dampens the influence of the very top
    ranks; 60 is the value from the original paper.

    Returns [(position, fused_score), ...] best first.
    """
    fused = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking):
            fused[position] = fused.get(position, 0.0) + 1.0 / (k + rank + 1)

    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)


def search(index, query, top_k=5, depth=50, per_paper=2):
    rankings = [
        bm25_ranking(index, query, depth),
        dense_ranking(index, query, depth),
    ]

    hits, taken = [], collections.Counter()
    for position, score in rrf_fuse(rankings):
        chunk = dict(index["chunks"][position])
        if per_paper and taken[chunk["paper_id"]] >= per_paper:
            continue

        taken[chunk["paper_id"]] += 1
        chunk["score"] = round(score, 5)
        hits.append(chunk)
        if len(hits) >= top_k:
            break

    return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--per-paper", type=int, default=2,
                        help="max chunks from one paper (0 = no cap)")
    args = parser.parse_args()

    if args.build:
        build_index(args.data)

    if args.query:
        index = load_index(args.data)
        for hit in search(index, args.query, args.top_k,
                          per_paper=args.per_paper or None):
            print(f"\n[{hit['score']}] {hit['paper_id']} "
                  f"p{hit['page']} ({hit['section']})")
            print("   ", hit["text"][:220])