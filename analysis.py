"""Variance decomposition over the claim store, and a small fitted model.

The system groups claims by (dataset, metric) and reports the spread as
divergence. That construct assumes the spread is worth reporting. This asks
how much of it the obvious factors explain.

Part 1, variance ratios (eta squared) - descriptive, nothing fitted:
  - between datasets: do datasets differ in difficulty
  - between methods:  do methods differ in strength
  - within a dataset: once a dataset's own mean is removed, how much of the
                      remaining spread does the method explain

The third bears on the design. High means the spread inside a dataset is
method variation, which is legitimate and should be reported with
attribution rather than called disagreement. Low means the spread is not
explained by which method was run, which points at differing protocols,
incommensurable metrics sharing a name, or extraction error.

Part 2, a ridge regression predicting reported accuracy from one-hot dataset
and method, scored out of sample with whole papers held out. Tables from one
paper share a template and a protocol, so a random row split would leak
layout between train and test; the split is by paper for that reason.

With --shared-only the corpus is restricted to datasets that at least two
papers report, so the regression measures cross-paper agreement rather than
dataset coverage.
"""

import argparse
import collections
import json
import pathlib
import sqlite3

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import candidates

MIN_CLAIMS = 3          # drop singleton groups: a group of one has no variance


def accuracy_rows(rows, metric="accuracy"):
    """In: all claims. Does: keeps one metric, so values are on one scale.
    Returns: the filtered rows."""
    return [row for row in rows if str(row["metric"]) == metric]


def shared_only(rows, minimum=2):
    """In: the claims. Does: keeps only datasets reported by at least
    `minimum` different papers, so a held-out paper's datasets are ones the
    training papers also report. Without this the regression measures
    dataset coverage rather than cross-paper agreement.
    Returns: the kept rows."""
    papers = collections.defaultdict(set)
    for row in rows:
        papers[str(row["dataset"])].add(str(row["paper"]))
    keep = {dataset for dataset, seen in papers.items() if len(seen) >= minimum}
    return [row for row in rows if str(row["dataset"]) in keep]


def drop_rare(rows, field, minimum=MIN_CLAIMS):
    """In: the claims and a field. Does: removes rows whose group has fewer
    than `minimum` claims, because a group of one contributes no within-group
    variance and inflates the between-group share. Returns: the kept rows."""
    counts = {}
    for row in rows:
        counts[row[field]] = counts.get(row[field], 0) + 1
    return [row for row in rows if counts[row[field]] >= minimum]


def eta_squared(values, groups):
    """In: the values and one group label per value. Does: computes the share
    of total variance that lies between groups rather than within them.
    Returns: (eta squared, number of groups)."""
    values = np.asarray(values, dtype=float)
    labels = np.asarray(groups, dtype=object)
    grand = values.mean()
    total = ((values - grand) ** 2).sum()
    if total == 0:
        return 0.0, len(set(groups))

    between = 0.0
    for label in set(groups):
        chunk = values[labels == label]
        between += len(chunk) * (chunk.mean() - grand) ** 2
    return between / total, len(set(groups))


def centre_by(values, groups):
    """In: the values and group labels. Does: subtracts each group's own mean,
    leaving only the variation inside groups. Returns: the centred values."""
    values = np.asarray(values, dtype=float)
    labels = np.asarray(groups, dtype=object)
    centred = values.copy()
    for label in set(groups):
        mask = labels == label
        centred[mask] -= values[mask].mean()
    return centred


def one_hot(rows, fields):
    """In: the claims and which fields to encode. Does: builds a 0/1 design
    matrix, one column per distinct value of each field.
    Returns: (matrix, column names)."""
    columns, names = [], []
    for field in fields:
        for value in sorted({str(row[field]) for row in rows}):
            columns.append([1.0 if str(row[field]) == value else 0.0
                            for row in rows])
            names.append(f"{field}={value}")
    return np.array(columns).T, names


def grouped_r2(features, target, groups, alpha=1.0, folds=5):
    """In: the design matrix, the values to predict, and a group label per
    row. Does: ridge regression scored out of sample with whole papers held
    out, never split across folds. Returns: R squared on held-out rows.

    A negative value is a real outcome, not an error: it means the fitted
    coefficients generalise across papers worse than the global mean, which
    would say reported accuracy is not predictable from dataset and method
    alone once a different paper is the one reporting it."""
    target = np.asarray(target, dtype=float)
    predicted = np.zeros_like(target)
    splitter = GroupKFold(n_splits=min(folds, len(set(groups))))
    for train, test in splitter.split(features, target, groups):
        model = Ridge(alpha=alpha).fit(features[train], target[train])
        predicted[test] = model.predict(features[test])
    residual = ((target - predicted) ** 2).sum()
    total = ((target - target.mean()) ** 2).sum()
    return 1.0 - residual / total if total else 0.0


def report(rows):
    """In: the filtered claims. Does: runs the variance decomposition and the
    held-out regression, printing both with the numbers needed to read them.
    Returns: the results as a dict, for the README."""
    values = [float(row["value"]) for row in rows]
    datasets = [str(row["dataset"]) for row in rows]
    methods = [str(row["method"]) for row in rows]
    papers = [str(row["paper"]) for row in rows]

    eta_dataset, n_datasets = eta_squared(values, datasets)
    eta_method, n_methods = eta_squared(values, methods)
    within = centre_by(values, datasets)
    eta_method_within, _ = eta_squared(within, methods)

    spread = float(np.std(values))
    spread_within = float(np.std(within))

    print(f"claims                        : {len(rows)}")
    print(f"papers                        : {len(set(papers))}")
    print(f"datasets / methods            : {n_datasets} / {n_methods}")
    print(f"sd of reported accuracy       : {spread:.4f}")
    print(f"sd within a dataset           : {spread_within:.4f}")
    print()
    print("variance ratios (eta squared)")
    print(f"  between datasets            : {eta_dataset:.3f}")
    print(f"  between methods             : {eta_method:.3f}")
    print(f"  methods, within a dataset   : {eta_method_within:.3f}"
          f"   <-- the one that matters")
    print()
    if eta_method_within > 0.5:
        print("  Most of the spread inside a dataset is explained by which")
        print("  method was run, so an attributed range is the right answer")
        print("  and 'divergence' is largely legitimate method variation.")
    else:
        print("  Less than half the spread inside a dataset is explained by")
        print("  which method was run. The rest is differing protocols,")
        print("  incommensurable metrics sharing a name, or extraction error -")
        print("  none of which grouping by (dataset, metric) can separate.")

    print()
    print("ridge regression, whole papers held out")
    fitted = {}
    for label, fields in [("dataset only", ["dataset"]),
                          ("method only", ["method"]),
                          ("dataset + method", ["dataset", "method"])]:
        matrix, _ = one_hot(rows, fields)
        score = grouped_r2(matrix, values, papers)
        fitted[label] = score
        print(f"  held-out R2, {label:18}: {score:+.3f}")

    return {"claims": len(rows), "papers": len(set(papers)),
            "datasets": n_datasets, "methods": n_methods,
            "sd": spread, "sd_within_dataset": spread_within,
            "eta_dataset": eta_dataset, "eta_method": eta_method,
            "eta_method_within_dataset": eta_method_within,
            "held_out_r2": fitted}


def main():
    parser = argparse.ArgumentParser(
        description="Decompose the variance in reported accuracy.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--metric", default="accuracy")
    parser.add_argument("--shared-only", action="store_true",
                        help="restrict to datasets reported by >=2 papers")
    parser.add_argument("--out", default="data/analysis.json")
    args = parser.parse_args()

    connection = sqlite3.connect(pathlib.Path(args.data) / "claims.db")
    rows = candidates.load_rows(connection)
    rows = accuracy_rows(rows, args.metric)
    if args.shared_only:
        rows = shared_only(rows)
    rows = drop_rare(rows, "dataset")
    rows = drop_rare(rows, "method")

    if len(rows) < 10:
        raise SystemExit(f"only {len(rows)} claims left after filtering; "
                         "nothing to decompose")

    result = report(rows)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()