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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    args = parser.parse_args()

    check_collection(args.data)
