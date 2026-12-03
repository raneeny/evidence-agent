"""
Step 1 of the pipeline: find papers and download them.

Uses the arXiv API directly (Atom XML) so there is no extra dependency
and nothing hidden behind a wrapper.

Run:
    python collect.py --out data --per-query 15
"""

import argparse
import json
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET

import requests

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"

# The topic. Several narrow queries beat one broad query:
# arXiv ranks by relevance per query, so this gives better coverage.
QUERIES = [
    'abs:"multivariate time series classification" AND abs:"deep learning"',
    'abs:"time series anomaly detection" AND abs:"deep learning"',
    'abs:"time series classification" AND abs:"benchmark"',
    'abs:"interpretable time series classification"',
]


def search_arxiv(query, max_results=15):
    """Ask arXiv for papers matching one query. Returns a list of dicts."""
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return parse_atom(response.text)


def parse_atom(xml_text):
    """Pull the fields we need out of the Atom feed arXiv returns."""
    root = ET.fromstring(xml_text)
    papers = []

    for entry in root.findall(f"{ATOM}entry"):
        # The id looks like http://arxiv.org/abs/2004.14356v1 -> keep 2004.14356v1
        arxiv_id = entry.findtext(f"{ATOM}id", "").rsplit("/", 1)[-1]
        pdf_url = next(
            (
                link.get("href")
                for link in entry.findall(f"{ATOM}link")
                if link.get("title") == "pdf"
            ),
            None,
        )
        if not arxiv_id or not pdf_url:
            continue
        pdf_url = pdf_url.replace("http://", "https://", 1)

        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": clean(entry.findtext(f"{ATOM}title", "")),
                "abstract": clean(entry.findtext(f"{ATOM}summary", "")),
                "published": entry.findtext(f"{ATOM}published", "")[:10],
                "authors": [
                    a.findtext(f"{ATOM}name", "")
                    for a in entry.findall(f"{ATOM}author")
                ],
                "pdf_url": pdf_url,
            }
        )

    return papers


def clean(text):
    """arXiv wraps text over lines; collapse the whitespace."""
    return " ".join(text.split())


def deduplicate(papers):
    """Same paper can match several queries. Keep the first occurrence."""
    seen, unique = set(), []
    for paper in papers:
        base_id = paper["arxiv_id"].split("v")[0]
        if base_id not in seen:
            seen.add(base_id)
            unique.append(paper)
    return unique


def download_pdf(paper, pdf_dir):
    """Download one PDF. Skips if already there, so reruns are cheap."""
    path = os.path.join(pdf_dir, f"{paper['arxiv_id']}.pdf")
    if os.path.exists(path):
        return path

    response = requests.get(paper["pdf_url"], timeout=120)
    response.raise_for_status()
    with open(path, "wb") as f:
        f.write(response.content)
    return path


def collect(queries, per_query, out_dir):
    """Search every query, deduplicate, download the PDFs, write papers.json."""
    pdf_dir = os.path.join(out_dir, "pdfs")
    os.makedirs(pdf_dir, exist_ok=True)

    found = []
    for query in queries:
        print(f"searching: {query}")
        found += search_arxiv(query, per_query)
        time.sleep(3)  # arXiv asks for 3 seconds between API calls

    papers = deduplicate(found)
    print(f"{len(found)} hits -> {len(papers)} unique papers")

    kept = []
    for paper in papers:
        try:
            paper["pdf_path"] = download_pdf(paper, pdf_dir)
            kept.append(paper)
            print(f"  ok   {paper['arxiv_id']}  {paper['title'][:60]}")
        except Exception as error:
            # One bad PDF should not stop the run. Record it and move on.
            print(f"  fail {paper['arxiv_id']}: {error}")
        time.sleep(1)

    meta_path = os.path.join(out_dir, "papers.json")
    with open(meta_path, "w") as f:
        json.dump(kept, f, indent=2)

    print(f"\n{len(kept)} papers in {pdf_dir}")
    print(f"metadata: {meta_path}")
    return kept


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--per-query", type=int, default=15)
    args = parser.parse_args()

    collect(QUERIES, args.per_query, args.out)