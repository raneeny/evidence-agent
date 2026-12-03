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
    base_ids = [p["arxiv_id"].split("v")[0] for p in papers]
    duplicates = [i for i, n in collections.Counter(base_ids).items() if n > 1]
    print(f"duplicate arxiv ids   : {len(duplicates)}")

    # A file can exist and still be unusable.
    missing = [p for p in papers if not os.path.exists(p["pdf_path"])]
    broken = [
        p for p in papers
        if os.path.exists(p["pdf_path"]) and not is_real_pdf(p["pdf_path"])
    ]
    tiny = [
        p for p in papers
        if os.path.exists(p["pdf_path"]) and os.path.getsize(p["pdf_path"]) < 20_000
    ]
    print(f"pdfs missing on disk  : {len(missing)}")
    print(f"pdfs that are not pdfs: {len(broken)}")
    print(f"pdfs under 20 KB      : {len(tiny)}  (suspiciously small)")

    years = collections.Counter(p["published"][:4] for p in papers)
    print(f"years                 : {dict(sorted(years.items()))}")

    print("\ntitles:")
    for p in papers:
        print(f"  {p['published'][:4]}  {p['title'][:70]}")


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