"""
Sanity checks for each pipeline stage.

Not a test suite -- a quick way to see whether a stage produced something
usable before building the next stage on top of it.

Run:
    python check_data.py --data data
"""

import argparse
import collections
import json
import os
import re

import collect  # for base_id, so both files agree on what a duplicate is


def load(data_dir, name):
    """Read one of the pipeline's JSON files, or return None if missing."""
    path = os.path.join(data_dir, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def is_real_pdf(path):
    """A PDF starts with the bytes %PDF. An HTML error page saved as .pdf
    does not -- that is the failure this catches."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"%PDF"
    except OSError:
        return False


def check_collection(data_dir):
    """Did collect.py produce a usable corpus?"""
    papers = load(data_dir, "papers.json")
    if papers is None:
        print("papers.json missing -- run collect.py first")
        return

    print(f"papers in papers.json : {len(papers)}")

    # Every record should have the fields the next stage reads.
    required = ["arxiv_id", "title", "pdf_path", "published"]
    incomplete = [p for p in papers if not all(p.get(k) for k in required)]
    print(f"records missing fields: {len(incomplete)}")

    # Duplicates would skew retrieval: the same text twice looks like
    # two independent sources agreeing.
    base_ids = [collect.base_id(p["arxiv_id"]) for p in papers]
    duplicates = [i for i, n in collections.Counter(base_ids).items() if n > 1]
    print(f"duplicate arxiv ids   : {len(duplicates)}")

    # A file can exist and still be unusable.
    missing = [p for p in papers if not os.path.exists(p.get("pdf_path", ""))]
    broken = [
        p for p in papers
        if os.path.exists(p.get("pdf_path", "")) and not is_real_pdf(p["pdf_path"])
    ]
    tiny = [
        p for p in papers
        if os.path.exists(p.get("pdf_path", "")) and os.path.getsize(p["pdf_path"]) < 20_000
    ]
    print(f"pdfs missing on disk  : {len(missing)}")
    print(f"pdfs that are not pdfs: {len(broken)}")
    print(f"pdfs under 20 KB      : {len(tiny)}  (suspiciously small)")

    # Which query found which paper: a query contributing nothing is a
    # wasted request and a sign the term is wrong.
    by_query = collections.Counter()
    for p in papers:
        for q in p.get("found_by", ["(no provenance)"]):
            by_query[q] += 1
    print("hits per query        :")
    for q, n in by_query.most_common():
        print(f"   {n:3d}  {q[:68]}")

    # .get with a fallback: this script must survive the bad data it is
    # meant to detect, rather than crashing on it.
    years = collections.Counter(p.get("published", "")[:4] or "?" for p in papers)
    print(f"years                 : {dict(sorted(years.items()))}")

    print("\ntitles:")
    for p in papers:
        print(f"  {p.get('published', '????')[:4]}  {p.get('title', '(no title)')[:70]}")


def check_ingestion(data_dir):
    """Did ingest.py recover enough text, tables and figures to work with?"""
    papers = load(data_dir, "papers.json")
    chunks = load(data_dir, "chunks.json")
    tables = load(data_dir, "tables.json")
    figures = load(data_dir, "figures.json")

    if chunks is None:
        print("chunks.json missing -- run ingest.py first")
        return

    n_papers = len(papers) if papers else 0
    print(f"chunks  : {len(chunks)}  ({len(chunks)/max(n_papers,1):.0f} per paper)")
    print(f"tables  : {len(tables)}  ({len(tables)/max(n_papers,1):.1f} per paper)")
    print(f"figures : {len(figures)}")

    # A paper with no chunks was not parsed at all -- scanned, or an
    # unusual layout. Those papers are invisible to retrieval.
    with_chunks = {c["paper_id"] for c in chunks}
    silent = [p["arxiv_id"] for p in (papers or []) if p["arxiv_id"] not in with_chunks]
    print(f"papers with no chunks : {len(silent)}")
    if silent:
        print("   ", silent[:8])

    # Section labels are what let a citation say "Section 4.2, p.6".
    # Mostly "unknown" means the heading regex is not matching this layout.
    sections = collections.Counter(c["section"] for c in chunks)
    unknown = sections.get("unknown", 0)
    print(f"chunks labelled unknown: {unknown} ({100*unknown/len(chunks):.0f}%)")
    print(f"most common sections   : {[s for s, _ in sections.most_common(6)]}")

    # Results tables are what the claim extraction reads. No tables means
    # no claims, which means no conflicts to detect.
    papers_with_tables = len({t["paper_id"] for t in (tables or [])})
    print(f"papers with >=1 table  : {papers_with_tables}/{n_papers}")

    # Empty or near-empty chunks waste retrieval slots.
    short = [c for c in chunks if len(c["text"].split()) < 20]
    print(f"chunks under 20 words  : {len(short)}")

    # Some PDFs extract without word spacing, depending on font encoding.
    # The text looks present and the counts look fine, but BM25 has no
    # tokens to match and the embedding is meaningless. Detected by
    # absurd average word length.
    def mean_word_length(text):
        words = text.split()
        return sum(len(w) for w in words) / max(len(words), 1)

    spaceless = [c for c in chunks if mean_word_length(c["text"]) > 14]
    print(f"chunks with no spacing : {len(spaceless)} "
          f"({100*len(spaceless)/len(chunks):.0f}%)")
    if spaceless:
        affected = collections.Counter(c["paper_id"] for c in spaceless)
        print(f"   papers affected     : {len(affected)}")
        print(f"   worst               : {affected.most_common(3)}")
        print(f"   sample              : {spaceless[0]['text'][:90]}")

    # Reference lists are long and never the evidence for a claim, so
    # they dilute retrieval. Worth knowing how much of the index they are.
    refs = [c for c in chunks if c["section"] == "references"]
    print(f"chunks in references   : {len(refs)} "
          f"({100*len(refs)/len(chunks):.0f}% of the index)")

    # The precondition for conflict detection: do different papers report
    # on the SAME benchmark? Measured on extracted tables, not abstracts,
    # because a table is where a comparable number actually lives.
    benchmarks = [
        "UEA", "UCR", "PhysioNet", "MIMIC", "SMD", "SMAP", "MSL", "SWaT",
        "PSM", "SleepEEG", "Epilepsy", "HAR", "PenDigits", "FaceDetection",
        "ArticularyWord", "MotorImagery", "SpokenArabic", "CMAPSS",
    ]
    shared = collections.Counter()
    for table in (tables or []):
        seen_here = {
            b for b in benchmarks
            if re.search(r"\b" + re.escape(b), table["grid"], re.I)
        }
        for b in seen_here:
            shared[b] += 1

    print("benchmarks in tables   :")
    if not shared:
        print("    none found -- conflict detection has nothing to compare")
    for name, n in shared.most_common(6):
        print(f"   {n:3d} tables mention {name}")

    missing_images = [f for f in (figures or []) if not f.get("image_path")]
    print(f"figures with no image  : {len(missing_images)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument(
        "--stage",
        default="collection",
        choices=["collection", "ingestion"],
        help="which stage's output to check",
    )
    args = parser.parse_args()

    if args.stage == "collection":
        check_collection(args.data)
    else:
        check_ingestion(args.data)