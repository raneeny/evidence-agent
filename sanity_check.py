"""
Sanity checks for every pipeline stage.

Not a test suite -- a quick way to see whether a stage produced something
usable before building the next stage on top of it. A test asks "is the
code correct?"; these ask "is the output usable?", and those fail
independently: download_pdf can behave perfectly and still save an HTML
error page.

Prints rather than asserts, because several of these numbers are not
automatically good or bad. Two duplicate ids might be fine; twenty means
something is broken.

Run:
    python sanity_check.py --data data --stage collection
    python sanity_check.py --data data --stage ingestion
    python sanity_check.py --data data --stage index
    python sanity_check.py --data data --stage claims
    python sanity_check.py --data data --stage tools
    python sanity_check.py --data data --stage all
"""

import argparse
import collections
import json
import os
import re
import time

import collect  # for base_id, so this file and collect.py agree on duplicates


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


def check_index(data_dir):
    """Did index.py produce a usable, self-consistent index?"""
    index_dir = os.path.join(data_dir, "index")
    vectors_path = os.path.join(index_dir, "vectors.npy")
    chunks_path = os.path.join(index_dir, "chunks.json")

    if not os.path.exists(vectors_path):
        print("index missing -- run: python index.py --data data --build")
        return

    import numpy as np

    vectors = np.load(vectors_path)
    with open(chunks_path) as f:
        indexed = json.load(f)

    print(f"indexed chunks        : {len(indexed)}")
    print(f"vectors               : {vectors.shape}")

    # The single most dangerous failure here. vectors.npy row i must be
    # the embedding of indexed[i]. If they drift apart, every result
    # cites the wrong chunk, and nothing looks broken -- the scores are
    # still plausible and the text is still real.
    aligned = len(indexed) == vectors.shape[0]
    print(f"rows match chunks     : {aligned}"
          f"{'' if aligned else '  <-- MISALIGNED, rebuild the index'}")

    # search() uses a dot product as cosine similarity, which is only
    # valid if the vectors are unit length.
    norms = np.linalg.norm(vectors, axis=1)
    print(f"vector norms          : min {norms.min():.3f} max {norms.max():.3f}"
          f"  (expect ~1.0)")

    # A zero vector matches nothing; a NaN poisons every comparison.
    print(f"zero vectors          : {int((norms < 1e-6).sum())}")
    print(f"vectors with NaN      : {int(np.isnan(vectors).any(axis=1).sum())}")

    # Near-duplicate text wastes retrieval slots: two copies of one
    # passage look like two sources agreeing.
    texts = collections.Counter(c["text"] for c in indexed)
    repeated = [t for t, n in texts.items() if n > 1]
    print(f"duplicate chunk texts : {len(repeated)}")

    # What the filters removed, as a share of the original.
    all_chunks = load(data_dir, "chunks.json")
    if all_chunks:
        removed = len(all_chunks) - len(indexed)
        print(f"filtered out          : {removed} of {len(all_chunks)} "
              f"({100 * removed / len(all_chunks):.0f}%)")

    papers = len({c["paper_id"] for c in indexed})
    print(f"papers represented    : {papers}")


def check_claims(data_dir):
    """Is the claim store comparable, and are its values plausible?"""
    db_path = os.path.join(data_dir, "claims.db")
    if not os.path.exists(db_path):
        print("claims.db missing -- run: python claims.py --data data --extract")
        return

    import sqlite3

    connection = sqlite3.connect(db_path)
    try:
        total = connection.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    except sqlite3.OperationalError:
        print("claims.db has no claims table -- the extraction did not finish")
        return

    papers, tables, datasets, methods = connection.execute(
        "SELECT COUNT(DISTINCT paper_id), COUNT(DISTINCT table_id),"
        " COUNT(DISTINCT dataset), COUNT(DISTINCT method) FROM claims"
    ).fetchone()
    print(f"claims                : {total}")
    print(f"from papers / tables  : {papers} / {tables}")
    print(f"datasets / methods    : {datasets} / {methods}")

    print("metrics               :")
    for metric, n in connection.execute(
        "SELECT metric, COUNT(*) FROM claims GROUP BY metric ORDER BY 2 DESC"
    ):
        print(f"   {n:5d}  {metric}")

    # Bounded metrics must sit in [0, 1] after rescaling. Anything
    # outside means to_fraction did not fire, and that single failure
    # turns every percent-vs-fraction pair into a false conflict.
    bounded = ("accuracy", "f1", "auc", "auroc", "auprc", "precision", "recall")
    out_of_range = connection.execute(
        "SELECT COUNT(*) FROM claims WHERE metric IN ({}) "
        "AND (value < 0 OR value > 1)".format(",".join("?" * len(bounded))),
        bounded,
    ).fetchone()[0]
    print(f"\nbounded values outside [0,1]: {out_of_range}"
          f"{'' if out_of_range == 0 else '  <-- rescaling failed'}")

    # Exact 0 or 1 is occasionally real but usually a parsing artefact.
    extremes = connection.execute(
        "SELECT COUNT(*) FROM claims WHERE value IN (0.0, 1.0)"
    ).fetchone()[0]
    print(f"values exactly 0 or 1       : {extremes}")

    # One paper supplying most claims means one big table dominates the
    # store, and cross-paper comparison will be thin.
    top = connection.execute(
        "SELECT paper_id, COUNT(*) FROM claims GROUP BY paper_id"
        " ORDER BY 2 DESC LIMIT 3"
    ).fetchall()
    print(f"claims per paper, top 3     : {top}")

    # The same cell reported twice within one table is an extraction
    # error rather than a disagreement -- a useful quality signal.
    within = connection.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT table_id, method, dataset, metric
            FROM claims GROUP BY table_id, method, dataset, metric
            HAVING COUNT(DISTINCT value) > 1
        )
        """
    ).fetchone()[0]
    print(f"same cell twice in a table  : {within}  (extraction error signal)")

    # The precondition for the whole conflict component.
    comparable = connection.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT method, dataset, metric FROM claims
            GROUP BY method, dataset, metric
            HAVING COUNT(DISTINCT paper_id) > 1
        )
        """
    ).fetchone()[0]
    print(f"\ncells reported by >1 paper  : {comparable}")
    if comparable < 10:
        print("   no cell is reported by more than one paper; cross-paper "
          "conflict detection is therefore untested on this corpus")
# ---------------------------------------------------------------- tools
# `tools` is imported inside the function: importing it loads the
# retrieval index and the embedding model, which the other stages do not
# need and should not wait for.

def show_tool(name, result, expect_evidence=True):
    """Print one tool's outcome and say whether it looks usable."""
    text = result.get("text", "")
    evidence = result.get("evidence", [])

    ok = bool(text)
    if expect_evidence and not evidence:
        ok = False

    print(f"  {'ok  ' if ok else 'EMPTY'} {name:22} "
          f"{len(text):5} chars, {len(evidence)} evidence")
    # Up to three lines: inspect_figure returns the caption and the
    # vision model's reading on separate lines, and both need judging.
    for line in text.split("\n")[:3]:
        print(f"        {line[:110]}")
    return ok


def check_tools(data_dir="data"):
    # Imported here, not at module level: importing tools loads the
    # retrieval index and the embedding model, which the other stages do
    # not need and should not wait for.
    import tools

    results = {}

    print("retrieval")
    started = time.time()
    results["retrieve_text"] = show_tool(
        "retrieve_text",
        tools.retrieve_text("what accuracy does MiniRocket reach on UEA",
                            data_dir),
    )
    print(f"        {time.time() - started:.1f}s "
          f"(includes loading the index and embedding model)")

    print("\nclaim store")
    results["query_claims/dataset"] = show_tool(
        "query_claims dataset",
        tools.query_claims(data_dir, dataset="PenDigits"),
    )
    results["query_claims/alias"] = show_tool(
        "query_claims alias",
        tools.query_claims(data_dir, dataset="ArabicDigits", method="IT"),
        expect_evidence=False,   # may legitimately be absent
    )
    results["query_claims/absent"] = show_tool(
        "query_claims absent",
        tools.query_claims(data_dir, dataset="NoSuchDataset"),
        expect_evidence=False,   # absence is the correct answer here
    )

    print("\ncomputation")
    results["run_python"] = show_tool(
        "run_python",
        tools.run_python(
            "vals = [r['value'] for r in rows if r['metric'] == 'accuracy']\n"
            "print('accuracy claims:', len(vals))\n"
            "print('mean:', round(sum(vals) / len(vals), 4))",
            data_dir,
        ),
    )
    results["run_python/refuses"] = show_tool(
        "run_python refuses",
        tools.run_python("import os\nprint(os.listdir('.'))", data_dir),
        expect_evidence=False,   # refusal carries no evidence
    )

    print("\nfigures")
    found = tools.find_figures("accuracy", data_dir)
    print(f"  {'ok  ' if found else 'EMPTY'} find_figures          "
          f"{len(found)} caption matches")
    if found:
        print(f"        {found[0]['caption'][:100]}")

    started = time.time()
    results["inspect_figure"] = show_tool(
        "inspect_figure",
        tools.inspect_figure("accuracy", "What does this show? One sentence.",
                             data_dir),
    )
    print(f"        {time.time() - started:.1f}s (vision model)")

    print("\nliterature search")
    results["search_literature"] = show_tool(
        "search_literature",
        tools.search_literature("shapelet transform time series", 3),
    )

    print("\ndispatch")
    results["call_tool/known"] = show_tool(
        "call_tool known",
        tools.call_tool("query_claims", {"dataset": "Epilepsy"}, data_dir),
    )
    results["call_tool/unknown"] = show_tool(
        "call_tool unknown",
        tools.call_tool("no_such_tool", {}, data_dir),
        expect_evidence=False,   # an error message, not evidence
    )

    failed = [name for name, ok in results.items() if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print(f"failing: {failed}")
    return results

def check_agent(data):
    """Logic checks for verify.py. No model, no index, no data directory -
    the `data` argument is accepted only so every check has one signature."""
    import verify

    evidence = [
        {"paper_id": "2305.16642v1", "page": 20, "dataset": "PenDigits",
         "metric": "accuracy", "method": "ConvTran", "value": 0.9871},
        {"paper_id": "2511.02152v2", "page": 32, "dataset": "PenDigits",
         "metric": "accuracy", "method": "GE/NP", "value": 0.2170},
    ]
    one = evidence[:1]
    pages, values = verify.evidence_pages(one), verify.evidence_values(one)

    def status_of(sentence):
        return verify.check_sentence(sentence, pages, values)["status"]

    cases = [
        ("real citation and value",
         status_of("ConvTran reaches 0.9871 (2305.16642v1 p20)."), "supported"),
        ("percent form of the same value",
         status_of("ConvTran reaches 98.71% (2305.16642v1 p20)."), "supported"),
        ("page number not read as a value",
         status_of("See the results table (2305.16642v1 p20)."), "supported"),
        ("rounded value still matches",
         status_of("ConvTran reaches 0.987 (2305.16642v1 p20)."), "supported"),
        ("fabricated citation",
         status_of("ConvTran reaches 0.9871 (9999.00001v1 p3)."), "unsupported"),
        ("right paper, wrong page",
         status_of("ConvTran reaches 0.9871 (2305.16642v1 p99)."), "unsupported"),
        ("fabricated value",
         status_of("ConvTran reaches 0.7500 (2305.16642v1 p20)."), "unsupported"),
        ("value with no citation",
         status_of("Accuracy is about 0.9871."), "unattributed"),
        ("prose with no claim",
        status_of("The corpus covers several archives."), "no claim"),
        ("no evidence at all", verify.evidence_status([]), "missing"),
        ("evidence that disagrees", verify.evidence_status(evidence), "divergent"),
        ("evidence that agrees", verify.evidence_status(one), "supported"),
        ("missing triggers a correction",
         bool(verify.correction([])[1]), True),
        ("supported triggers nothing",
         bool(verify.correction(one)[1]), False),
        ("paper_id label copied into the citation",
         status_of("ConvTran reaches 0.9871 (paper_id 2305.16642v1 p20)."), "supported"),
         ("citation without parentheses still resolves",
         status_of("0.9871 from ConvTran in 2305.16642v1 p20"), "supported"),
        ("page written with a dot",
         status_of("ConvTran reaches 0.9871 (2305.16642v1, p. 20)."), "supported"),
        ("arXiv id digits not read as a reported value",
         verify.numbers("ConvTran reaches 0.9871 (paper_id 2305.16642v1 p20)."), [0.9871]),
        ("unreadable citation shape is not support",
         status_of("ConvTran reaches 0.9871 [2305.16642v1 page 20]."), "unsupported"),
        ("a bare paper id beside a real citation is prose",
         status_of("See Figure 8 of 2305.16642v1, where ConvTran reaches "
                   "0.9871 (2305.16642v1 p20)."), "supported"),
        ("text-only evidence can never grade divergent",
         verify.evidence_status([{"paper_id": "2611.31525v1", "page": 26,
                                  "text": "accuracy 83.46"}]), "supported"),
                                          ("a bulleted list is one claim per line",
         len(verify.sentences("Values vary.\n- 0.9871 from ConvTran\n- 0.2170 from GE/NP")), 3),
            ("value with no citation",
         status_of("Accuracy is about 0.9871."), "unattributed"),
    ]

    passed = 0
    for name, got, want in cases:
        ok = got == want
        passed += ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got!r} (want {want!r})")
    print(f"\n  {passed}/{len(cases)} passed")
    
CHECKS = {
    "collection": check_collection,
    "ingestion": check_ingestion,
    "index": check_index,
    "claims": check_claims,
    "tools": check_tools,
    "agent": check_agent,
    # add check_agent and check_evaluation here as those stages land
}


def check_all(data_dir):
    """Run every stage in pipeline order."""
    for name, check in CHECKS.items():
        print(f"\n{'=' * 64}\n{name.upper()}\n{'=' * 64}")
        try:
            check(data_dir)
        except Exception as error:
            # One stage not yet run should not stop the rest.
            print(f"  could not run: {error.__class__.__name__}: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument(
        "--stage",
        default="all",
        choices=list(CHECKS) + ["all"],
        help="which stage's output to check",
    )
    args = parser.parse_args()

    if args.stage == "all":
        check_all(args.data)
    else:
        CHECKS[args.stage](args.data)