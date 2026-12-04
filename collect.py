"""
Step 1 of the pipeline: find papers and download them.

Uses the arXiv API directly (Atom XML) so there is no extra dependency
and nothing hidden behind a wrapper.

Writes:
    data/papers.json          one record per paper, with provenance
    data/collection_meta.json what was run, when, and with which queries
    data/pdfs/                the PDFs

Run:
    python collect.py --out data --per-query 15
"""

import argparse
import datetime
import json
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET

import requests

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"

# The topic. Several narrow queries beat one broad query: arXiv ranks by
# relevance per query, so this samples four neighbourhoods of the
# literature rather than the top N of one cluster.
QUERIES = [
    'abs:"multivariate time series classification" AND abs:"deep learning"',
    'abs:"time series anomaly detection" AND abs:"deep learning"',
    'abs:"time series classification" AND abs:"benchmark"',
    'abs:"time series classification" AND (abs:"interpretable" OR abs:"explainable")',
    'abs:"UEA archive" OR abs:"UCR archive"',
    'abs:"UEA" AND abs:"multivariate time series"',
]


def base_id(arxiv_id):
    """Strip the version suffix: 2004.14356v2 -> 2004.14356

    rsplit, not split: an id may contain an earlier 'v', and only the
    trailing version should be removed. check_data.py imports this so the
    two files cannot disagree about what counts as a duplicate.
    """
    return arxiv_id.rsplit("v", 1)[0]


def fetch(url, timeout=60, tries=3):
    """GET a URL, retrying on transient failures with a growing wait.

    A single network blip should not permanently drop a paper from the
    corpus. Retries only help transient errors, so a 404 is not retried.
    """
    for attempt in range(tries):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.HTTPError as error:
            # "is not None", not truthiness: a Response object is falsy
            # whenever the status is an error, so `if error.response`
            # would be False for exactly the responses we care about.
            response = error.response
            status = response.status_code if response is not None else None
            # 4xx other than rate limiting will not succeed on retry.
            if status and status < 500 and status != 429:
                raise
            last = error
        except requests.RequestException as error:
            last = error

        if attempt < tries - 1:
            wait = 2 ** attempt * 3          # 3s, 6s, 12s
            print(f"    retry in {wait}s ({last.__class__.__name__})")
            time.sleep(wait)

    raise last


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
    return parse_atom(fetch(url).text)


def parse_atom(xml_text):
    """Pull the fields we need out of the Atom feed arXiv returns."""
    root = ET.fromstring(xml_text)
    papers = []

    for entry in root.findall(f"{ATOM}entry"):
        # The id looks like http://arxiv.org/abs/2004.14356v1 -> keep the tail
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


def search_all(queries, per_query):
    """Run every query and merge the results, keeping provenance.

    Returns (unique_papers, hits_per_query). Each paper gains a 'found_by'
    list naming the queries that matched it -- so a query that contributed
    nothing is visible, rather than silently wasting a request.
    """
    by_id, per_query_hits = {}, {}

    for query in queries:
        print(f"searching: {query}")
        hits = search_arxiv(query, per_query)
        per_query_hits[query] = len(hits)

        for paper in hits:
            key = base_id(paper["arxiv_id"])
            if key in by_id:
                # Both v1 and v2 of a paper can appear in one query's
                # results, so guard against listing the query twice.
                if query not in by_id[key]["found_by"]:
                    by_id[key]["found_by"].append(query)
            else:
                paper["found_by"] = [query]
                by_id[key] = paper

        time.sleep(3)  # arXiv asks for 3 seconds between API calls

    return list(by_id.values()), per_query_hits


def download_pdf(paper, pdf_dir):
    """Download one PDF. Skips if already there, so reruns are cheap."""
    path = os.path.join(pdf_dir, f"{paper['arxiv_id']}.pdf")
    if os.path.exists(path):
        return path

    response = fetch(paper["pdf_url"], timeout=120)
    with open(path, "wb") as f:
        f.write(response.content)
    return path

def collect_from_manifest(out_dir):
    """In: the data directory. Does: re-downloads exactly the papers listed
    in papers.json, instead of searching arXiv again. Returns: the records.

    arXiv search results change over time, so re-running the search builds a
    different corpus. This is what makes the recorded corpus rebuildable."""
    with open(os.path.join(out_dir, "papers.json")) as f:
        papers = json.load(f)

    pdf_dir = os.path.join(out_dir, "pdfs")
    os.makedirs(pdf_dir, exist_ok=True)

    kept, failed = [], []
    for n, paper in enumerate(papers, 1):
        try:
            paper["pdf_path"] = download_pdf(paper, pdf_dir)
            kept.append(paper)
            print(f"  {n:3d}/{len(papers)} ok   {paper['arxiv_id']}")
        except Exception as error:
            failed.append(paper["arxiv_id"])
            print(f"  {n:3d}/{len(papers)} fail {paper['arxiv_id']}: {error}")
        time.sleep(1)

    print(f"\n{len(kept)} downloaded, {len(failed)} failed")
    return kept

def write_manifest(out_dir, queries, per_query, per_query_hits, n_unique, kept):
    """Record how this corpus was produced.

    papers.json says what we got; this says how. Without it the corpus
    cannot be rebuilt or audited.
    """
    manifest = {
        "collected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "queries": queries,
        "per_query": per_query,
        "hits_per_query": per_query_hits,
        "unique_after_dedup": n_unique,
        "downloaded": len(kept),
        "arxiv_api": ARXIV_API,
    }
    path = os.path.join(out_dir, "collection_meta.json")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return path


def collect(queries, per_query, out_dir):
    """Search, merge, download, and record what happened."""
    pdf_dir = os.path.join(out_dir, "pdfs")
    os.makedirs(pdf_dir, exist_ok=True)

    papers, per_query_hits = search_all(queries, per_query)
    total_hits = sum(per_query_hits.values())
    print(f"{total_hits} hits -> {len(papers)} unique papers")

    kept, failed = [], []
    for paper in papers:
        try:
            paper["pdf_path"] = download_pdf(paper, pdf_dir)
            kept.append(paper)
            print(f"  ok   {paper['arxiv_id']}  {paper['title'][:60]}")
        except Exception as error:
            # One bad PDF should not stop the run. Record it and move on.
            failed.append(paper["arxiv_id"])
            print(f"  fail {paper['arxiv_id']}: {error}")
        time.sleep(1)

    with open(os.path.join(out_dir, "papers.json"), "w") as f:
        json.dump(kept, f, indent=2)

    manifest_path = write_manifest(
        out_dir, queries, per_query, per_query_hits, len(papers), kept
    )

    print(f"\n{len(kept)} papers downloaded, {len(failed)} failed")
    for query, n in per_query_hits.items():
        print(f"  {n:3d} hits  {query}")
    print(f"manifest: {manifest_path}")
    return kept


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--per-query", type=int, default=15)
    parser.add_argument("--from-manifest", action="store_true",
                        help="re-download the papers in papers.json instead "
                             "of searching arXiv again")
    args = parser.parse_args()

    if args.from_manifest:
        collect_from_manifest(args.out)
    else:
        collect(QUERIES, args.per_query, args.out)   # your existing line