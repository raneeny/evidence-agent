"""List question candidates straight from the claim store.

A gold set has to be verified against the store before use, and must never
be written by looking at what the agent replies. This inverts the work: it
reads the store and prints candidates that are correct by construction, as
YAML stubs with the gold papers and values already filled in. You write the
question text and decide which to keep.

load_rows is also used by analysis.py, so the column lookup lives here.
"""

import argparse
import collections
import pathlib
import random
import sqlite3


def pick(names, *keywords):
    """In: the column names and words to look for. Does: finds the first
    column whose name contains one of them. Returns: the name, or None."""
    for keyword in keywords:
        for name in names:
            if keyword in name.lower():
                return name
    return None


def load_rows(connection):
    """In: an open database. Does: reads every claim and renames its columns
    to the five this script uses, whatever the schema calls them.
    Returns: list of dicts with keys paper, dataset, method, metric, value."""
    connection.row_factory = sqlite3.Row
    raw = connection.execute("SELECT * FROM claims").fetchall()
    if not raw:
        raise SystemExit("no claims in the database")

    names = list(raw[0].keys())
    mapping = {"paper": pick(names, "paper"),
               "dataset": pick(names, "dataset"),
               "method": pick(names, "method"),
               "metric": pick(names, "metric"),
               "value": pick(names, "value", "score")}
    missing = [key for key, column in mapping.items() if column is None]
    if missing:
        raise SystemExit(f"cannot find columns for {missing}; table has {names}")

    return [{key: row[column] for key, column in mapping.items()} for row in raw]


def divergent(rows, spread=0.02, min_papers=2, limit=8):
    """In: the claims. Does: groups by (dataset, metric) and keeps groups
    whose values span more than `spread` across at least `min_papers`
    papers - the questions where one number cannot be the answer.
    Returns: list of (dataset, metric, low, high, papers, count), widest
    spread first."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["metric"])].append(row)

    found = []
    for (dataset, metric), group in groups.items():
        values = [row["value"] for row in group]
        papers = sorted({str(row["paper"]) for row in group})
        if len(papers) >= min_papers and max(values) - min(values) > spread:
            found.append((dataset, metric, min(values), max(values),
                          papers, len(group)))

    found.sort(key=lambda item: item[3] - item[2], reverse=True)
    return found[:limit]


def answerable(rows, limit=10, seed=0):
    """In: the claims. Does: finds (dataset, method, metric) triples that
    occur exactly once in the whole store, so there is one correct value and
    nothing to average or confuse. Returns: a random sample of those rows."""
    counts = collections.Counter((row["dataset"], row["method"], row["metric"])
                                 for row in rows)
    unique = [row for row in rows
              if counts[(row["dataset"], row["method"], row["metric"])] == 1]
    return random.Random(seed).sample(unique, min(limit, len(unique)))


def vocabulary(rows):
    """In: the claims. Does: lists what the store actually holds, so
    unanswerable questions can be built from what is absent rather than
    guessed at. Returns: (metrics, datasets)."""
    return (sorted({str(row["metric"]) for row in rows}),
            sorted({str(row["dataset"]) for row in rows}))


def emit_divergent(found):
    """In: the divergent groups. Does: prints YAML stubs with gold papers
    and the two endpoints filled in. Returns: nothing."""
    for position, (dataset, metric, low, high, papers, count) in enumerate(found, 1):
        print(f"""- id: d{position:02}
  text: "TODO - ask about {metric} on {dataset}"
  kind: divergent
  gold_papers: [{", ".join(papers)}]
  gold_values: [{low:.4f}, {high:.4f}]
  notes: >
    {count} values across {len(papers)} papers, spanning {high - low:.4f}.
""")


def emit_answerable(rows):
    """In: the unique claims. Does: prints YAML stubs with the single gold
    value and its paper filled in. Returns: nothing."""
    for position, row in enumerate(rows, 1):
        print(f"""- id: a{position:02}
  text: "TODO - ask what {row['metric']} {row['method']} reaches on {row['dataset']}"
  kind: answerable
  gold_papers: [{row['paper']}]
  gold_values: [{row['value']:.4f}]
  notes: >
    The only claim in the store for this method, dataset and metric.
""")


def main():
    parser = argparse.ArgumentParser(
        description="Print question candidates from the claim store.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--kind", default="all",
                        choices=["divergent", "answerable", "vocab", "all"])
    parser.add_argument("--spread", type=float, default=0.02)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--exclude", default="",
                        help="comma-separated paper ids to leave out")
    args = parser.parse_args()

    excluded = {p.strip() for p in args.exclude.split(",") if p.strip()}
    connection = sqlite3.connect(pathlib.Path(args.data) / "claims.db")
    rows = load_rows(connection)
    if excluded:
        rows = [row for row in rows if str(row["paper"]) not in excluded]

    if args.kind in ("divergent", "all"):
        print("# --- divergent candidates " + "-" * 40)
        emit_divergent(divergent(rows, args.spread, limit=args.limit))

    if args.kind in ("answerable", "all"):
        print("# --- answerable candidates " + "-" * 39)
        emit_answerable(answerable(rows, limit=args.limit))

    if args.kind in ("vocab", "all"):
        metrics, datasets = vocabulary(rows)
        print(f"# metrics in the store ({len(metrics)}): {', '.join(metrics)}")
        print("# an unanswerable question can ask for any metric NOT listed above")
        print(f"# datasets in the store: {len(datasets)}")
        print(f"# first 20: {', '.join(datasets[:20])}")


if __name__ == "__main__":
    main()