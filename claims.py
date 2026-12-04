"""
Step 4 of the pipeline: turn results tables into structured claims, then
find where papers disagree.

A claim is a (method, dataset, metric, value) tuple -- the same shape the
ORKG leaderboard work uses for empirical AI papers. Once claims are
structured, "do these papers agree?" becomes a query rather than a
reading task.

Needs Ollama running with a tool-capable model.

Extract:
    python claims.py --data data --extract
    python claims.py --data data --extract --limit 10     # trial run
Report:
    python claims.py --data data --report
"""

import argparse
import collections
import hashlib
import json
import os
import re
import sqlite3
import time

import requests

OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"

# Grids are truncated before the prompt is built. A very long grid makes
# a long prompt, which a 7B model on a laptop takes minutes to read.
MAX_GRID = 2500

# Hard cap on generated tokens. Without it the model can run away on a
# messy grid and spend minutes emitting JSON that will be discarded.
MAX_TOKENS = 2000

# Dataset and archive names that mark a table as worth reading. Tables
# without any of these are skipped, which keeps the LLM call count down:
# a table of hyperparameters has no comparable claims in it.
BENCHMARK_HINTS = [
    "UEA", "UCR", "ArticularyWord", "AtrialFibrillation", "BasicMotions",
    "CharacterTrajectories", "Cricket", "DuckDuckGeese", "EigenWorms",
    "Epilepsy", "EthanolConcentration", "ERing", "FaceDetection",
    "FingerMovements", "HandMovementDirection", "Handwriting", "Heartbeat",
    "InsectWingbeat", "JapaneseVowels", "Libras", "LSST", "MotorImagery",
    "NATOPS", "PenDigits", "PEMS-SF", "PhonemeSpectra", "RacketSports",
    "SelfRegulationSCP1", "SelfRegulationSCP2", "SpokenArabicDigits",
    "StandWalkJump", "UWaveGestureLibrary", "PhysioNet", "MIMIC",
    "SMD", "SMAP", "MSL", "SWaT", "PSM",
]

# Papers abbreviate the same dataset and method differently, so without
# aliasing every paper occupies its own namespace and no two papers ever
# report the "same" cell. Hand-curated from the UEA archive's standard
# shorthand and the usual abbreviations in this literature -- it does not
# generalise to another field, which is a stated limitation.
DATASET_ALIASES = {
    "arabicdigits": "spokenarabicdigits",
    "spokenarabic": "spokenarabicdigits",
    "sad": "spokenarabicdigits",
    "selfregscp1": "selfregulationscp1",
    "srs1": "selfregulationscp1",
    "scp1": "selfregulationscp1",
    "selfregscp2": "selfregulationscp2",
    "srs2": "selfregulationscp2",
    "scp2": "selfregulationscp2",
    "articularyword": "articularywordrecognition",
    "aw": "articularywordrecognition",
    "awr": "articularywordrecognition",
    "af": "atrialfibrillation",
    "bm": "basicmotions",
    "ct": "charactertrajectories",
    "ddg": "duckduckgeese",
    "ew": "eigenworms",
    "ec": "ethanolconcentration",
    "er": "ering",
    "fd": "facedetection",
    "fm": "fingermovements",
    "hmd": "handmovementdirection",
    "hw": "handwriting",
    "hb": "heartbeat",
    "iw": "insectwingbeat",
    "insectwingbeat": "insectwingbeat",
    "jv": "japanesevowels",
    "lib": "libras",
    "mi": "motorimagery",
    "nato": "natops",
    "pd": "pendigits",
    "pemssf": "pems",
    "phoneme": "phonemespectra",
    "ps": "phonemespectra",
    "rs": "racketsports",
    "swj": "standwalkjump",
    "uw": "uwavegesturelibrary",
    "uwave": "uwavegesturelibrary",
}

METHOD_ALIASES = {
    "it": "inceptiontime",
    "inception": "inceptiontime",
    "dcnn": "disjointcnn",
    "hc2": "hivecotev2",
    "hive": "hivecotev2",
    "hivecote2": "hivecotev2",
    "mlstmfcn": "mlstmfcn",
    "weaselmuse": "weaselmuse",
    "musewea sel": "weaselmuse",
    "stc": "shapelettransform",
    "cif": "canonicalintervalforest",
    "drcif": "drcif",
    "rdst": "randomdilatedshapelet",
    "ts": "tst",
}

# Normalised dataset names, used to detect a transposed table: a
# "method" that is really a dataset name means the model swapped the
# rows and the columns.
DATASET_VOCAB = None  # built lazily from the hints and the alias targets

# Metrics that live on a 0-1 scale, so a value above 1 must be a
# percentage and needs rescaling before anything is compared.
BOUNDED_METRICS = {
    "accuracy", "f1", "auc", "auroc", "auprc", "precision", "recall",
}

# Matched as substrings, in order, because a header is rarely just the
# metric name: "Acc (x)", "Mean Accuracy (%)", "F1-score over 30 datasets".
# An exact-match dictionary rejected all of those and silently discarded
# every claim. Order matters -- the more specific pattern must come
# first, or "acc" would swallow "accuracy" and "mse" would swallow "rmse".
METRIC_PATTERNS = [
    ("auroc", "auroc"),
    ("auprc", "auprc"),
    ("roc auc", "auroc"),
    ("accuracy", "accuracy"),
    ("acc", "accuracy"),
    ("f1", "f1"),
    ("fscore", "f1"),
    ("precision", "precision"),
    ("recall", "recall"),
    ("rmse", "rmse"),
    ("mse", "mse"),
    ("mae", "mae"),
    ("rank", "rank"),
    ("auc", "auc"),
    ("ari", "ari"),
    ("adjusted rand", "ari"),
    ("nmi", "nmi"),
    ("silhouette", "silhouette"),
]

# Metrics that cannot plausibly exceed 100, used to reject a number that
# is clearly something else -- a results table often mixes accuracies
# with training times, and "17300" is not an accuracy.
BOUNDED_MAX = 100.0

PROMPT = """You are reading a results table from a machine learning paper.
{caption}

Report the table in a compact form: the metric once, the methods once,
and one row per dataset.

Rules:
- "methods" are the systems being compared, usually the column headers.
- Each row is one dataset, with its values in the same order as "methods".
- Copy names exactly as written.
- Copy values exactly as written. Use null for empty, "N/A" or "-".
- Leave out columns that are not the metric, such as training time or
  number of parameters.
- Take the metric from the header, or from the caption if the header
  does not name it.
- If the table is transposed, with methods as row labels, still report
  it in the shape below.
- If this is not a results table with numeric scores, return
  {{"metric": "", "methods": [], "rows": []}}.
- Do not invent rows or columns.

Table:
{grid}

Return JSON of this shape:
{{"metric": "accuracy",
  "methods": ["MethodA", "MethodB"],
  "rows": [{{"dataset": "Epilepsy", "values": ["0.98", "0.96"]}}]}}"""


RETRY_PROMPT = """This is a results table from a machine learning paper
comparing several methods across several datasets.
{caption}

The metric is not named in the header or the caption. In this literature a
table of datasets against methods, with values between 0 and 1 or between
0 and 100, reports classification accuracy. Assume accuracy unless the
table clearly says otherwise.

Rules:
- "methods" are the systems compared, usually the column headers. Leave out
  columns that are not the metric, such as train size, number of
  parameters, series length or rank.
- Each row is one dataset, values in the same order as "methods".
- Copy names and values exactly as written. Use null for empty or "N/A".
- Headers are sometimes merged by PDF extraction, as in
  "SC ResNet50 ResNet152". Split them into the separate methods they name.
- Never invent a name. Every method and dataset name you report must
  appear in the table text above, copied from it.
- If the method or dataset names are not legible in the table, return
  {{"metric": "", "methods": [], "rows": []}}. Returning nothing is
  correct and useful; inventing names like "MethodA" or "Dataset1" is
  not, and will be discarded.
- If the table really is not a comparison of methods over datasets,
  return {{"metric": "", "methods": [], "rows": []}}.

Table:
{grid}

Return JSON of this shape:
{{"metric": "accuracy",
  "methods": ["MethodA", "MethodB"],
  "rows": [{{"dataset": "Epilepsy", "values": ["0.98", "0.96"]}}]}}"""


def cache_path(cache_dir, prompt):
    """Where a response for this exact prompt is stored."""
    digest = hashlib.sha256(f"{MODEL}:{prompt}".encode()).hexdigest()[:20]
    return os.path.join(cache_dir, f"{digest}.json")


def ask_llm(prompt, cache_dir="cache", timeout=180):
    """Send a prompt to Ollama, caching the reply on disk.

    The cache is what makes a long extraction run restartable: an
    interrupted run resumes instead of repeating hours of generation.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = cache_path(cache_dir, prompt)

    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    response = requests.post(
        OLLAMA,
        json={
            "model": MODEL,
            "stream": False,
            "format": "json",          # forces syntactically valid JSON
            "keep_alive": "10m",       # keep the model resident between tables
            "options": {"temperature": 0, "num_predict": MAX_TOKENS},
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    reply = response.json()["message"]["content"]

    with open(path, "w") as f:
        json.dump(reply, f)
    return reply


def table_captions(data_dir):
    """Map (paper_id, page) to the table captions on that page.

    The metric is often named only in the caption -- the header just
    says "Acc (x)" or nothing at all. Giving the model the caption is
    what lets it report a metric instead of "-".
    """
    path = os.path.join(data_dir, "figures.json")
    if not os.path.exists(path):
        return {}

    with open(path) as f:
        assets = json.load(f)

    captions = collections.defaultdict(list)
    for asset in assets:
        if asset.get("kind") == "table":
            captions[(asset["paper_id"], asset["page"])].append(asset["caption"])
    return captions


def mentions_benchmark(grid):
    """Does this table name a dataset or archive we recognise?"""
    return any(
        re.search(r"\b" + re.escape(name), grid, re.IGNORECASE)
        for name in BENCHMARK_HINTS
    )


def looks_like_results_matrix(grid, min_rows=4, min_columns=3):
    """Does this look like a comparison matrix, whatever it names?

    A lexical filter misses tables whose datasets are not in the hint
    list -- the UCR univariate archive has over a hundred names. This
    looks at the shape instead: several labelled rows, several columns,
    and mostly numeric cells.
    """
    rows = [r for r in grid.split("\n") if r.strip()]
    if len(rows) < min_rows:
        return False

    numeric_rows = 0
    for row in rows[1:]:
        cells = [c.strip() for c in row.split("|")]
        if len(cells) < min_columns:
            continue
        numbers = sum(1 for c in cells if re.fullmatch(r"[-+]?\d*\.?\d+%?", c))
        if numbers >= min_columns - 1 and numbers >= len(cells) / 2:
            numeric_rows += 1

    return numeric_rows >= min_rows - 1


def is_results_table(grid):
    """Worth sending to the model?"""
    return mentions_benchmark(grid) or looks_like_results_matrix(grid)


# The model is asked for {"claims": [...]} but small models wrap the list
# under another key, or return a bare array, or capitalise the fields.
# Rejecting those shapes silently loses every claim, so each is accepted.
LIST_KEYS = ("claims", "results", "data", "rows", "entries", "table", "items")

FIELD_ALIASES = {
    "method": ["method", "model", "approach", "classifier", "algorithm",
               "name", "technique"],
    "dataset": ["dataset", "datasetname", "data", "benchmark", "task"],
    "metric": ["metric", "measure", "criterion", "metricname", "scoretype"],
    "value": ["value", "score", "result", "number", "performance"],
}


def matrix_claims(data):
    """Expand the compact table form into one claim per cell.

    The flat form repeats the method, dataset and metric on every claim,
    so a 10x7 table needs ~1750 generated tokens and gets truncated
    mid-JSON. Naming each method once costs about a quarter of that, and
    it mirrors how the table is actually laid out.

    Returns None if the reply is not in this shape, so the caller can
    fall back to the flat form.
    """
    methods, rows = data.get("methods"), data.get("rows")
    if not isinstance(methods, list) or not isinstance(rows, list):
        return None

    metric = data.get("metric", "")
    claims_found = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        dataset = row.get("dataset") or row.get("name")
        values = row.get("values")
        if not dataset or not isinstance(values, list):
            continue

        for method, value in zip(methods, values):
            if value in (None, "", "-", "N/A"):
                continue
            claims_found.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "metric": metric,
                    "value": value,
                }
            )
    return claims_found


def claim_list(data):
    """Find the list of claim objects in whatever the model returned."""
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]

    if isinstance(data, dict):
        for key in LIST_KEYS:
            if isinstance(data.get(key), list):
                return [d for d in data[key] if isinstance(d, dict)]

        # Any list of objects, whatever it is called.
        for value in data.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value

        # A single claim returned bare, not wrapped in a list.
        if any(k.lower() in FIELD_ALIASES["value"] for k in data):
            return [data]

    return []


def field(claim, which):
    """Read one field from a claim, whatever the model chose to call it."""
    flat = {
        str(k).lower().replace(" ", "").replace("_", ""): v
        for k, v in claim.items()
    }
    for alias in FIELD_ALIASES[which]:
        value = flat.get(alias.replace(" ", "").replace("_", ""))
        if value not in (None, "", []):
            return value
    return None


def extract_claims(table, cache_dir="cache", timeout=180, debug=False):
    """Ask the model for the claims in one table."""
    caption = table.get("caption", "")
    prompt = PROMPT.format(
        caption=f"Caption: {caption}\n" if caption else "",
        grid=table["grid"][:MAX_GRID],
    )
    reply = ask_llm(prompt, cache_dir, timeout)
    if debug:
        print(f"    raw reply: {str(reply)[:600]}")

    try:
        data = json.loads(reply)
    except (json.JSONDecodeError, TypeError):
        if debug:
            print("    reply was not valid JSON")
        return []

    # Compact form first, flat form as a fallback.
    found = matrix_claims(data)
    if found is None:
        found = claim_list(data)

    # Second chance. A real results table whose metric is named nowhere
    # makes the model give up, because the prompt tells it to take the
    # metric from the header or the caption. The retry states the
    # convention explicitly. Only empty results reach here, so cached
    # successes are untouched.
    if not found:
        retry = ask_llm(
            RETRY_PROMPT.format(
                caption=f"Caption: {caption}\n" if caption else "",
                grid=table["grid"][:MAX_GRID],
            ),
            cache_dir,
            timeout,
        )
        try:
            data = json.loads(retry)
        except (json.JSONDecodeError, TypeError):
            data = {}
        found = matrix_claims(data) or claim_list(data) or []
        if debug and found:
            print(f"    retry recovered {len(found)} claims")

    if debug:
        print(f"    parsed {len(found)} raw claims")
    return found


def dataset_vocab():
    """Every normalised dataset name we know about."""
    global DATASET_VOCAB
    if DATASET_VOCAB is None:
        names = {re.sub(r"[^a-z0-9]", "", n.lower()) for n in BENCHMARK_HINTS}
        names |= set(DATASET_ALIASES.values())
        names |= set(DATASET_ALIASES.keys())
        DATASET_VOCAB = {n for n in names if len(n) > 3}
    return DATASET_VOCAB


# Table headers carry decoration that is not part of the name:
# "ResNet [23]", "InceptionTime (2020)", "ROCKET*", "MiniRocket (ours)".
# Stripping punctuation alone turns "ResNet [23]" into "resnet23", a
# different key from "resnet" -- so two papers citing the same baseline
# never match. Bracketed content is removed before normalising; a bare
# suffix like ResNet18 is left alone, since that is a real variant.
DECORATION = re.compile(
    r"\[[^\]]*\]|\([^)]*\)|[*†‡\u2020\u2021\u2191\u2193%]"
)

# Words that appear alongside a method name without being part of it.
NAME_NOISE = ("ours", "proposed", "baseline", "best", "std")

# Summary columns, not methods: a results table often ends with an
# average or a win count across datasets.
AGGREGATE_COLUMNS = {
    "average", "avg", "mean", "overall", "total", "avgwins", "wins",
    "avgrank", "meanrank", "count", "sum", "best", "numwins",
}


def strip_decoration(name):
    """Remove citation markers, footnote symbols and parenthetical notes."""
    cleaned = DECORATION.sub(" ", str(name))
    words = [
        w for w in cleaned.split()
        if w.strip("-_").lower() not in NAME_NOISE
    ]
    return " ".join(words) if words else cleaned


def normalize_name(name, aliases=None):
    """Lowercase, strip decoration and punctuation, resolve abbreviations.

    MiniRocket, MINIROCKET and Mini-Rocket collapse by stripping alone.
    "ResNet [23]" needs the decoration strip. ArabicDigits vs
    SpokenArabicDigits, or IT vs InceptionTime, need the alias map --
    and without all three, no two papers ever share a cell.
    """
    key = re.sub(r"[^a-z0-9]", "", strip_decoration(name).lower())
    if aliases:
        return aliases.get(key, key)
    return key


def normalize_metric(metric):
    """Map a metric to a canonical name, or None if unrecognised.

    Substring matching, because table headers carry extra text. Returns
    None for "-", "time", "parameters" and anything else that is not a
    quality metric, so those rows are dropped rather than compared
    against accuracies.
    """
    cleaned = re.sub(r"[^a-z0-9 ]", " ", str(metric).lower())
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None

    for pattern, canonical in METRIC_PATTERNS:
        if pattern in cleaned:
            return canonical
    return None


def parse_value(raw):
    """Read a number out of a table cell.

    Handles "0.724", "72.4", "72.4%", "0.724±0.01" and "72.4 (1.2)" by
    keeping the part before any uncertainty. Returns None for "N/A",
    "-" and anything non-numeric.
    """
    text = str(raw).strip().replace("%", "")
    text = re.split(r"[±(]", text)[0].strip()
    text = text.lstrip("*†‡ ")
    try:
        return float(text)
    except ValueError:
        return None
    

def to_fraction(value, metric):
    """Put bounded metrics on one scale.

    One paper writes accuracy as 0.724 and another as 72.4. Compared
    raw, every such pair looks like a huge disagreement -- this is the
    single most important normalisation in the file.
    """

    if metric in BOUNDED_METRICS and not 0 <= value <= BOUNDED_MAX:
        return value / 100.0
    return value


# Names the model emits when it cannot read the real labels. Observed
# in practice: MethodA, Method1, Dataset2, "Class 3". These are not in
# the paper, and when several papers produce the same placeholder they
# match each other and manufacture conflicts that do not exist.
PLACEHOLDER = re.compile(
    r"^(method|model|dataset|data|class|approach|algorithm|system|baseline"
    r"|column|row|feature|variable|group|set|task)"
    r"[\s_-]*([a-z]|\d+|[ivx]+)$",
    re.IGNORECASE,
)


def is_placeholder(name):
    """Is this a generic stand-in rather than a real name?"""
    return bool(PLACEHOLDER.match(str(name).strip()))


def name_in_grid(name, grid, minimum=3):
    """Does this name actually appear in the table it came from?

    The decisive check against fabrication. Anything the model reports
    that is not in the source text was invented -- whether a placeholder
    like "MethodA" or a plausible-looking name taken from elsewhere in
    the paper. Compared with punctuation and spacing removed, so
    "Disjoint-CNN" matches "Disjoint CNN" and a header merged by PDF
    extraction such as "SC ResNet50 ResNet152" still matches "ResNet50".

    Names shorter than `minimum` characters are not checked, since a
    two-letter string matches almost anything by chance.
    """
    key = re.sub(r"[^a-z0-9]", "", str(name).lower())
    if len(key) < minimum:
        return True
    return key in re.sub(r"[^a-z0-9]", "", grid.lower())


def looks_transposed(raw_claims):
    """Did the model read the row labels as methods?

    Decided for the whole table rather than per claim: if most of the
    "methods" are known dataset names, the two axes were swapped. A
    per-claim test cannot catch the case where both labels happen to be
    datasets, which is what happens on a table whose rows and columns
    are both dataset names.
    """
    methods = {str(field(c, "method")) for c in raw_claims}
    methods = {m for m in methods if m and m != "None"}
    if not methods:
        return False

    vocab = dataset_vocab()
    in_vocab = sum(
        1 for m in methods if normalize_name(m, DATASET_ALIASES) in vocab
    )
    return in_vocab > len(methods) / 2


def claim_rows(table, raw_claims, debug=False, return_dropped=False):
    """Turn the model's output into rows ready for the database.

    Drops anything that cannot be trusted. A claim we cannot compare is
    worse than no claim, and a wrongly parsed claim is worse still: this
    system exists to report evidence accurately, so a fabricated number
    in the store undermines the whole premise.
    """
    rows, dropped = [], collections.Counter()
    transposed = looks_transposed(raw_claims)
    if transposed and debug:
        print("      table looks transposed: swapping method and dataset")

    for claim in raw_claims:
        metric = normalize_metric(field(claim, "metric"))
        if metric is None:
            dropped["metric not a quality measure"] += 1
            continue

        value = parse_value(field(claim, "value"))
        if value is None:
            dropped["value not numeric"] += 1
            continue

        # A "method" whose name is itself a metric means the model
        # confused the rows with the columns, and every value it reports
        # for that column is meaningless. Observed in practice: methods
        # came back as ["Acc (x)", "Acc (y)", "Acc (z)"].
        if normalize_metric(field(claim, "method")) is not None:
            dropped["method name is a metric"] += 1
            continue

        # A bounded metric with a huge value is a mislabelled row --
        # typically a training time sharing the table with accuracies.
        if metric in BOUNDED_METRICS and value > BOUNDED_MAX:
            dropped["value out of range for metric"] += 1
            continue

        method_raw = field(claim, "method")
        dataset_raw = field(claim, "dataset")

        # Swapped for the whole table, not per claim, so a table whose
        # rows and columns are both dataset names is handled too.
        if transposed:
            method_raw, dataset_raw = dataset_raw, method_raw

        # Generic stand-ins are never real names.
        if is_placeholder(method_raw) or is_placeholder(dataset_raw):
            dropped["placeholder name, invented by the model"] += 1
            continue

        # A name absent from the source grid was not read from it.
        if not name_in_grid(method_raw, table["grid"]):
            dropped["method name not in the table"] += 1
            continue
        if not name_in_grid(dataset_raw, table["grid"]):
            dropped["dataset name not in the table"] += 1
            continue

        method = normalize_name(method_raw, METHOD_ALIASES)
        dataset = normalize_name(dataset_raw, DATASET_ALIASES)
        # Single characters are grid-parsing debris, not method names.
        if len(method) < 2 or len(dataset) < 2:
            dropped["name too short"] += 1
            continue

        # A summary column is not a method, and its value is an average
        # over datasets rather than a measurement on one.
        if method in AGGREGATE_COLUMNS or dataset in AGGREGATE_COLUMNS:
            dropped["summary column, not a method"] += 1
            continue

        # A dataset name in the method slot is wrong whichever way the
        # table was oriented. Observed after orientation handling:
        # "Epilepsy" as the method for EthanolConcentration, and "FD"
        # (FaceDetection) as a method. Resolved through the dataset
        # aliases first, so a two-letter abbreviation is recognised --
        # the vocabulary itself drops short names to avoid false hits.
        if normalize_name(method_raw, DATASET_ALIASES) in dataset_vocab():
            dropped["method is a dataset name"] += 1
            continue

        rows.append(
            (
                table["paper_id"],
                table["table_id"],
                table["page"],
                method,
                dataset,
                metric,
                to_fraction(value, metric),
                str(method_raw)[:80],
                str(dataset_raw)[:80],
            )
        )

    # Self-consistency: one table cannot report two different values for
    # the same (method, dataset, metric). If it does, the values were
    # mis-zipped against the labels, and nothing from this table can be
    # trusted -- so the whole table is discarded rather than partly kept.
    # Observed: one paper produced a cross-product of all methods against
    # all datasets, giving identical implausible spreads (0.14 to 0.992)
    # for several different datasets.
    seen = {}
    inconsistent = False
    for row in rows:
        key = (row[3], row[4], row[5])
        if key in seen and abs(seen[key] - row[6]) > 1e-9:
            inconsistent = True
            break
        seen[key] = row[6]

    if inconsistent:
        dropped["table self-inconsistent, all claims discarded"] += len(rows)
        if debug:
            print(f"      table self-inconsistent: discarding {len(rows)} claims")
        rows = []

    if debug and dropped:
        for reason, count in dropped.most_common():
            print(f"      dropped {count}: {reason}")
    return (rows, dropped) if return_dropped else rows


def init_db(path):
    """Create the claims table, replacing any previous run."""
    connection = sqlite3.connect(path)
    connection.execute("DROP TABLE IF EXISTS claims")
    connection.execute(
        """
        CREATE TABLE claims (
            paper_id     TEXT,
            table_id     TEXT,
            page         INTEGER,
            method       TEXT,   -- normalised
            dataset      TEXT,   -- normalised
            metric       TEXT,   -- canonical
            value        REAL,   -- rescaled where bounded
            method_raw   TEXT,   -- as printed, for citing back
            dataset_raw  TEXT
        )
        """
    )
    connection.commit()
    return connection


def extract_all(data_dir, limit=None, cache_dir="cache", timeout=180,
                debug=False):
    """Read every results table and fill the claims database."""
    with open(os.path.join(data_dir, "tables.json")) as f:
        tables = json.load(f)

    captions = table_captions(data_dir)
    for table in tables:
        found = captions.get((table["paper_id"], table["page"]), [])
        table["caption"] = found[0] if found else ""

    candidates = [t for t in tables if is_results_table(t["grid"])]
    print(f"{len(tables)} tables -> {len(candidates)} mention a benchmark")
    if limit:
        candidates = candidates[:limit]
        print(f"trial run: first {len(candidates)}")

    connection = init_db(os.path.join(data_dir, "claims.db"))
    total, empty, failed = 0, 0, []
    all_dropped, raw_total = collections.Counter(), 0

    for n, table in enumerate(candidates, 1):
        started = time.time()
        try:
            raw = extract_claims(table, cache_dir, timeout, debug)
        except Exception as error:
            # One slow or failing table must not end the run. Not cached,
            # so a later rerun retries it.
            failed.append(table["table_id"])
            print(f"  [{n}/{len(candidates)}] {table['table_id']}: "
                  f"FAILED ({error.__class__.__name__})")
            continue

        rows, dropped = claim_rows(table, raw, debug, return_dropped=True)
        all_dropped.update(dropped)
        raw_total += len(raw)
        if rows:
            connection.executemany(
                "INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?)", rows
            )
            connection.commit()
        else:
            empty += 1

        total += len(rows)
        print(f"  [{n}/{len(candidates)}] {table['table_id']}: "
              f"{len(rows)} claims  ({time.time() - started:.0f}s)")

    print(f"\n{raw_total} raw claims -> {total} kept "
          f"({len(candidates)} tables, {empty} yielded nothing, "
          f"{len(failed)} failed)")
    if all_dropped:
        print("why claims were dropped:")
        for reason, count in all_dropped.most_common():
            print(f"   {count:5d}  {reason}")
    if failed:
        print(f"failed tables: {failed}")
    return connection


def find_conflicts(connection, tolerance=0.02):
    """Group claims by (method, dataset, metric) and flag disagreement.

    Two kinds, reported separately because they mean different things:
      - cross-paper: the literature disagrees about the same number
      - within-paper: one paper reports two values for the same cell,
        which is more often an extraction error than a real
        inconsistency, and so doubles as a quality signal
    """
    rows = connection.execute(
        "SELECT method, dataset, metric, value, paper_id, page, method_raw,"
        " dataset_raw FROM claims"
    ).fetchall()

    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row[0], row[1], row[2])].append(row)

    conflicts = []
    for (method, dataset, metric), items in groups.items():
        values = [i[3] for i in items]
        spread = max(values) - min(values)
        if spread <= tolerance:
            continue

        papers = {i[4] for i in items}
        conflicts.append(
            {
                "method": items[0][6],
                "dataset": items[0][7],
                "metric": metric,
                "spread": round(spread, 4),
                "values": sorted(values),
                "papers": sorted(papers),
                "cross_paper": len(papers) > 1,
            }
        )

    return sorted(conflicts, key=lambda c: c["spread"], reverse=True)


def find_divergence(connection, min_papers=2, top=15):
    """Cells where several papers report the same dataset and metric.

    Distinct from find_conflicts, which needs the same *method* too.
    Several papers reporting accuracy on one dataset with different
    methods is not a contradiction -- the methods differ, so the numbers
    should. But it is the question a researcher actually asks, and an
    agent that answers it with a single number as if definitive is
    wrong. So this is the spread the agent must report, with the method
    and paper attached to every value.
    """
    rows = connection.execute(
        "SELECT dataset, metric, paper_id, method_raw, dataset_raw, value"
        " FROM claims"
    ).fetchall()

    groups = collections.defaultdict(list)
    for dataset, metric, paper, method_raw, dataset_raw, value in rows:
        groups[(dataset, metric)].append((paper, method_raw, dataset_raw, value))

    divergent = []
    for (dataset, metric), items in groups.items():
        papers = {i[0] for i in items}
        if len(papers) < min_papers:
            continue

        values = [i[3] for i in items]
        divergent.append(
            {
                "dataset": items[0][2],
                "metric": metric,
                "papers": len(papers),
                "low": round(min(values), 4),
                "high": round(max(values), 4),
                "spread": round(max(values) - min(values), 4),
                "n": len(items),
                "extremes": [
                    (i[0], i[1], round(i[3], 4))
                    for i in sorted(items, key=lambda x: x[3])[:1]
                    + sorted(items, key=lambda x: x[3])[-1:]
                ],
            }
        )

    return sorted(divergent, key=lambda d: d["spread"], reverse=True)[:top]


def rejected_metrics(data_dir, cache_dir="cache", top=12):
    """Which metric strings are being thrown away.

    441 claims dropped as "not a quality measure" is a quarter of
    everything extracted -- worth knowing whether those are genuinely
    not metrics, or names the pattern list does not recognise yet.
    """
    with open(os.path.join(data_dir, "tables.json")) as f:
        tables = json.load(f)

    captions = table_captions(data_dir)
    for table in tables:
        found = captions.get((table["paper_id"], table["page"]), [])
        table["caption"] = found[0] if found else ""

    counts = collections.Counter()
    for table in tables:
        if not is_results_table(table["grid"]):
            continue
        try:
            raw = extract_claims(table, cache_dir, timeout=5)
        except Exception:
            continue
        for claim in raw:
            value = field(claim, "metric")
            if normalize_metric(value) is None:
                counts[str(value)[:40]] += 1

    print("metric strings rejected, most common first:")
    for name, n in counts.most_common(top):
        print(f"   {n:5d}  {name!r}")
    return counts


def report(data_dir, tolerance=0.02, top=15):
    """Summarise the claim store and the conflicts in it."""
    connection = sqlite3.connect(os.path.join(data_dir, "claims.db"))

    counts = connection.execute(
        "SELECT COUNT(*), COUNT(DISTINCT paper_id), COUNT(DISTINCT dataset),"
        " COUNT(DISTINCT method) FROM claims"
    ).fetchone()
    print(f"claims : {counts[0]}")
    print(f"papers : {counts[1]}")
    print(f"datasets: {counts[2]}")
    print(f"methods : {counts[3]}")

    # Groups covered by more than one paper are the only ones where a
    # cross-paper conflict is even possible.
    comparable = connection.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT method, dataset, metric FROM claims
            GROUP BY method, dataset, metric
            HAVING COUNT(DISTINCT paper_id) > 1
        )
        """
    ).fetchone()[0]
    print(f"\n(method, dataset, metric) groups with >1 paper: {comparable}")

    conflicts = find_conflicts(connection, tolerance)
    cross = [c for c in conflicts if c["cross_paper"]]
    within = [c for c in conflicts if not c["cross_paper"]]
    print(f"conflicting groups: {len(cross)} cross-paper, "
          f"{len(within)} within-paper")

    print(f"\ntop {top} cross-paper disagreements (same method):")
    for conflict in cross[:top]:
        print(f"  {conflict['spread']:.3f}  {conflict['method']} / "
              f"{conflict['dataset']} / {conflict['metric']}")
        print(f"      values {conflict['values']}  papers {conflict['papers']}")
    if not cross:
        print("  none -- no cell is reported by two papers with the same method")

    divergent = find_divergence(connection, top=top)
    print(f"\ntop {top} divergent cells (same dataset+metric, any method):")
    for item in divergent:
        print(f"  spread {item['spread']:.3f}  {item['dataset']} / "
              f"{item['metric']}  "
              f"({item['papers']} papers, {item['n']} values, "
              f"{item['low']}-{item['high']})")
        for paper, method, value in item["extremes"]:
            print(f"      {value:<8} {method[:26]:28} {paper}")

    return conflicts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--timeout", type=int, default=180,
                        help="seconds to wait for one table")
    parser.add_argument("--debug", action="store_true",
                        help="print the model's raw reply per table")
    parser.add_argument("--rejected-metrics", action="store_true",
                        help="show which metric strings are being dropped")
    args = parser.parse_args()

    if args.extract:
        extract_all(args.data, args.limit, timeout=args.timeout,
                    debug=args.debug)
    if args.report:
        report(args.data, args.tolerance)
    if args.rejected_metrics:
        rejected_metrics(args.data)