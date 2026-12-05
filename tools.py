"""
Step 5a of the pipeline: what the agent can do.

Each tool is a plain function with no model involved, so it can be called
and checked directly. Every tool returns the same shape:

    {"text": "...", "evidence": [...]}

`text` is what goes back to the model. `evidence` is the list of sources
behind it, which is what verify.py checks the answer against -- an answer
can only be called supported if the evidence that supports it was actually
retrieved.

Check them:
    python tools.py --data data --check
"""

import argparse
import base64
import io
import json
import os
import re
import sqlite3
import contextlib

import requests

import claims as claims_module
import collect
import index as index_module

OLLAMA = "http://localhost:11434/api/chat"
VISION_MODEL = "qwen2.5vl:3b"

# Papers hidden from every tool. Set by the evaluation harness for the
# hold-out test. Each tool filters its data BEFORE building its text:
# filtering the finished text leaks aggregates computed over hidden rows,
# which is how an early version of the hold-out reported the exact range it
# was supposed to have removed.
EXCLUDE = set()

_INDEX = None
_FIGURES = None


# ---------------------------------------------------------------- helpers

def get_index(data_dir):
    """Load the retrieval index once per process."""
    global _INDEX
    if _INDEX is None:
        _INDEX = index_module.load_index(data_dir)
    return _INDEX


def get_figures(data_dir):
    """Load the figure and table captions once per process."""
    global _FIGURES
    if _FIGURES is None:
        path = os.path.join(data_dir, "figures.json")
        with open(path) as f:
            _FIGURES = json.load(f)
    return _FIGURES


def cite(kind, **fields):
    """One evidence record. Every claim the agent makes should point at
    one of these, so the shape is kept uniform across tools."""
    return {"kind": kind, **fields}


# ------------------------------------------------------------------ tools

def retrieve_text(query, data_dir="data", top_k=5):
    """Search the indexed papers for passages matching a query."""
    # Over-fetch when hiding papers, so the hold-out behaves like a corpus
    # that never held them rather than one with gaps in its top-k.
    wanted = top_k + 10 if EXCLUDE else top_k
    hits = index_module.search(get_index(data_dir), query, top_k=wanted)
    if EXCLUDE:
        hits = [hit for hit in hits if hit["paper_id"] not in EXCLUDE][:top_k]
    if not hits:
        return {"text": "No passages matched.", "evidence": []}

    lines, evidence = [], []
    for n, hit in enumerate(hits, 1):
        lines.append(
            f"[{n}] {hit['paper_id']} p{hit['page']} ({hit['section']}): "
            f"{hit['text'][:600]}"
        )
        evidence.append(
            cite(
                "chunk",
                chunk_id=hit["chunk_id"],
                paper_id=hit["paper_id"],
                page=hit["page"],
                section=hit["section"],
                text=hit["text"],
            )
        )

    return {"text": "\n\n".join(lines), "evidence": evidence}


def query_claims(data_dir="data", dataset=None, method=None, metric=None,
                 limit=40):
    """Look up reported numbers in the structured claim store.

    Names are matched after normalisation, so "IT" finds InceptionTime
    and "ArabicDigits" finds SpokenArabicDigits.
    """
    db_path = os.path.join(data_dir, "claims.db")
    if not os.path.exists(db_path):
        return {"text": "No claim store available.", "evidence": []}

    where, params = [], []
    if dataset:
        where.append("dataset = ?")
        params.append(claims_module.normalize_name(
            dataset, claims_module.DATASET_ALIASES))
    if method:
        where.append("method = ?")
        params.append(claims_module.normalize_name(
            method, claims_module.METHOD_ALIASES))
    if metric:
        canonical = claims_module.normalize_metric(metric)
        if canonical:
            where.append("metric = ?")
            params.append(canonical)

    # DISTINCT on the claim itself: a paper often repeats a table in an
    # appendix, which otherwise shows the same number twice and looks
    # like two pieces of evidence. MIN(page) keeps the first occurrence.
    sql = (
        "SELECT paper_id, MIN(page), method_raw, dataset_raw, metric, value"
        " FROM claims"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += (" GROUP BY paper_id, method, dataset, metric, value"
            " ORDER BY value DESC LIMIT ?")
    params.append(limit)

    rows = sqlite3.connect(db_path).execute(sql, params).fetchall()
    # Before the header below, which computes the count, the paper list and
    # the range from `rows`.
    if EXCLUDE:
        rows = [row for row in rows if row[0] not in EXCLUDE]
    if not rows:
        return {
            "text": "No reported numbers match that method, dataset and metric.",
            "evidence": [],
        }

    values = [r[5] for r in rows]
    papers = sorted({r[0] for r in rows})
    header = (
        f"{len(rows)} reported values from {len(papers)} paper(s), "
        f"range {min(values):.4f} to {max(values):.4f}."
    )
    if len(papers) > 1 and max(values) - min(values) > 0.02:
        header += (
            " These come from different papers and different methods, so"
            " report the range and attribute each value rather than giving"
            " a single number."
        )

    lines, evidence = [header], []
    for paper, page, method_raw, dataset_raw, canonical, value in rows:
        lines.append(
            f"  {value:<8.4f} {method_raw[:30]:32} {dataset_raw[:24]:26}"
            f" {canonical:9} {paper} p{page}"
        )
        evidence.append(
            cite(
                "claim",
                paper_id=paper,
                page=page,
                method=method_raw,
                dataset=dataset_raw,
                metric=canonical,
                value=value,
            )
        )

    return {"text": "\n".join(lines), "evidence": evidence}


def find_figures(query, data_dir="data", top_k=3):
    """Find figures and tables whose caption matches a query.

    Captions are compared with punctuation and spacing stripped, because
    PDF extraction loses word spacing in caption fonts: one real caption
    reads "TestaccuracyofGTNandotherbenchmarkmodels...". Matching on the
    raw text would only find single words that happen to be substrings.
    """
    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    scored = []
    for asset in get_figures(data_dir):
        if EXCLUDE and asset.get("paper_id") in EXCLUDE:
            continue
        caption = re.sub(r"[^a-z0-9]", "", asset.get("caption", "").lower())
        score = sum(1 for t in terms if t in caption)
        if score:
            scored.append((score, asset))

    scored.sort(key=lambda pair: -pair[0])
    return [asset for _, asset in scored[:top_k]]


def ask_vision(image_path, question, timeout=300):
    """Send one image and a question to the local vision model."""
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    response = requests.post(
        OLLAMA,
        json={
            "model": VISION_MODEL,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "user", "content": question, "images": [encoded]}
            ],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def inspect_figure(query, question, data_dir="data"):
    """Look at the figure or table that best matches `query` and answer
    `question` about it.

    The caption is returned alongside the model's reading, because the
    caption is the paper's own words while the reading is the vision
    model's interpretation -- the verifier needs to tell them apart.
    """
    candidates = find_figures(query, data_dir)
    if not candidates:
        return {"text": "No figure caption matched that query.", "evidence": []}

    asset = candidates[0]
    if not asset.get("image_path") or not os.path.exists(asset["image_path"]):
        return {
            "text": f"Caption only, image unavailable: {asset['caption']}",
            "evidence": [cite("figure", **{k: asset[k] for k in
                                           ("figure_id", "paper_id", "page")})],
        }

    reading = ask_vision(asset["image_path"], question)
    text = (
        f"{asset['kind'].title()} from {asset['paper_id']} p{asset['page']}.\n"
        f"Caption (the paper's words): {asset['caption']}\n"
        f"Vision model reading: {reading}"
    )
    return {
        "text": text,
        "evidence": [
            cite(
                "figure",
                figure_id=asset["figure_id"],
                paper_id=asset["paper_id"],
                page=asset["page"],
                caption=asset["caption"],
                reading=reading,
            )
        ],
    }


def run_python(code, data_dir="data"):
    """Run a short snippet over the claim store.

    The claims are provided as a list of dicts in `rows`, and `print` is
    how the snippet returns anything.

    This is not a sandbox. Imports, file access and network access are
    blocked by inspecting the source, which stops accidents rather than
    a determined attempt. Acceptable here because the only code reaching
    it comes from a local model answering a question about this corpus,
    and it is listed as a limitation rather than claimed as security.
    """
    if not code.strip():
        return {"text": "No code was given to run.", "evidence": []}

    banned = ("import", "open(", "__", "eval(", "exec(", "compile(",
              "globals", "locals", "getattr", "setattr", "subprocess")
    found = [word for word in banned if word in code]
    if found:
        return {
            "text": f"Refused: snippet uses {', '.join(found)}. "
                    f"Only arithmetic and loops over `rows` are allowed.",
            "evidence": [],
        }

    db_path = os.path.join(data_dir, "claims.db")
    rows = []
    if os.path.exists(db_path):
        cursor = sqlite3.connect(db_path).execute(
            "SELECT paper_id, page, method_raw, dataset_raw, metric, value"
            " FROM claims"
        )
        rows = [
            dict(zip(
                ("paper_id", "page", "method", "dataset", "metric", "value"),
                r,
            ))
            for r in cursor
        ]

    allowed = {
        "rows": rows, "print": print, "len": len, "sum": sum, "min": min,
        "max": max, "sorted": sorted, "round": round, "abs": abs,
        "set": set, "list": list, "dict": dict, "range": range, "zip": zip,
        "enumerate": enumerate, "float": float, "int": int, "str": str,
        "any": any, "all": all, "__builtins__": {},
    }

    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(code, allowed)          # noqa: S102 -- see docstring
    except Exception as error:
        return {
            "text": f"Error: {error.__class__.__name__}: {error}",
            "evidence": [],
        }

    printed = output.getvalue().strip()
    return {
        "text": printed or "The snippet printed nothing.",
        "evidence": [cite("computation", code=code, output=printed)],
    }


def indexed_ids(data_dir):
    """Base arXiv ids already in the local corpus."""
    path = os.path.join(data_dir, "papers.json")
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {collect.base_id(p["arxiv_id"]) for p in json.load(f)}


def search_literature(query, max_results=5, data_dir="data"):
    """Search arXiv for papers not yet in the corpus.

    Used when the indexed papers contain no evidence for the question --
    the agent's response to a missing-evidence verdict. Papers already
    indexed are filtered out: returning one of those tells the agent
    nothing it could not already retrieve.
    """
    # An exact-phrase search ("abs:\"...\"") matches almost nothing for a
    # multi-word query, so terms are searched unless the caller already
    # supplied arXiv field syntax.
    if re.match(r"\s*(abs|ti|au|all|cat):", query):
        search = query
    else:
        search = " AND ".join(f"abs:{term}" for term in query.split())

    try:
        found = collect.search_arxiv(search, max_results)
    except Exception as error:
        return {
            "text": f"arXiv search failed: {error.__class__.__name__}",
            "evidence": [],
        }

    already = indexed_ids(data_dir)
    fresh = [p for p in found if collect.base_id(p["arxiv_id"]) not in already]

    if not found:
        return {"text": f"No papers found on arXiv for: {search}",
                "evidence": []}
    if not fresh:
        return {
            "text": f"arXiv returned {len(found)} papers for '{search}', but "
                    f"all of them are already in the local index, so there is "
                    f"nothing new to add.",
            "evidence": [],
        }
    found = fresh

    lines, evidence = [], []
    for paper in found:
        lines.append(f"  {paper['published']} {paper['arxiv_id']}: "
                     f"{paper['title']}")
        evidence.append(
            cite("arxiv", arxiv_id=paper["arxiv_id"], title=paper["title"],
                 published=paper["published"])
        )

    return {
        "text": "These papers are on arXiv but not in the local index:\n"
                + "\n".join(lines),
        "evidence": evidence,
    }


# ------------------------------------------------- what the model is told

SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "retrieve_text",
            "description": "Search the indexed papers for passages matching "
                           "a query. This is the default tool. Use it for "
                           "definitions, for how a method works, for what a "
                           "paper does or claims, and for any question that "
                           "is not asking for a reported number. If no other "
                           "tool clearly applies, call this one.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "search terms"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_claims",
            "description": "Look up reported numeric results. Use this when "
                           "the question asks what score a method reaches, "
                           "or what is reported on a dataset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset": {"type": "string",
                                "description": "e.g. PenDigits"},
                    "method": {"type": "string",
                               "description": "e.g. InceptionTime"},
                    "metric": {"type": "string",
                               "description": "e.g. accuracy"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_figure",
            "description": "Look at a figure or table image and answer a "
                           "question about it. Use this when the answer "
                           "depends on a plot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "words to find the figure by"},
                    "question": {"type": "string",
                                 "description": "what to ask about it"},
                },
                "required": ["query", "question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run a short snippet over the reported numbers. "
                           "`rows` is a list of dicts with paper_id, method, "
                           "dataset, metric, value. Use print to return "
                           "results. No imports.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string",
                             "description": "python, no imports"},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_literature",
            "description": "Search arXiv for papers not in the local index. "
                           "Use this only when the indexed papers contain no "
                           "evidence for the question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
]


def call_tool(name, arguments, data_dir="data"):
    """Dispatch one tool call by name.

    Unknown names and bad arguments come back as text rather than
    raising, so a model mistake becomes something it can read and
    correct instead of ending the run.
    """
    handlers = {
        "retrieve_text": lambda a: retrieve_text(
            a.get("query", ""), data_dir, a.get("top_k", 5)),
        "query_claims": lambda a: query_claims(
            data_dir, a.get("dataset"), a.get("method"), a.get("metric")),
        "inspect_figure": lambda a: inspect_figure(
            a.get("query", ""), a.get("question", "Describe this."), data_dir),
        "run_python": lambda a: run_python(a.get("code", ""), data_dir),
        "search_literature": lambda a: search_literature(
            a.get("query", ""), a.get("max_results", 5), data_dir),
    }

    handler = handlers.get(name)
    if handler is None:
        return {
            "text": f"No tool called {name}. Available: "
                    f"{', '.join(handlers)}.",
            "evidence": [],
        }

    try:
        return handler(arguments if isinstance(arguments, dict) else {})
    except Exception as error:
        return {
            "text": f"{name} failed: {error.__class__.__name__}: {error}",
            "evidence": [],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        import check_tools
        check_tools.check_all(args.data)