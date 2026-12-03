# evidence-agent

An agentic question-answering system over the multivariate time-series
classification literature, in which every answer carries an **evidence
status** — `supported`, `divergent`, or `missing` — and that status decides
which tool the agent reaches for next, rather than a fixed
retrieve-then-answer pipeline.

*Built as a task for the L3S postdoc interview, December 2026.*

## Motivation

Reported results in deep learning for time series are hard to compare across
papers. A review of 18 influential anomaly-detection papers found recurring
methodological problems — leakage, modified datasets, unclear baselines — and
showed that reported relative performance is not easy to reproduce. In
forecasting, inconsistent test setups and biased comparisons have been
documented as obstacles to fair assessment.

A question-answering system over this literature therefore has to handle
three cases, not one:

- evidence that supports an answer,
- evidence that is **absent**, where the honest response is to abstain,
- evidence that **disagrees with itself**, where the honest response is to
  report the range rather than pick a number.

Most retrieval-augmented systems answer fluently in all three cases. This one
is built to tell them apart.

## Install

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Local models, via [Ollama](https://ollama.com):

```bash
ollama pull qwen2.5:7b        # agent and claim extraction
ollama pull qwen2.5vl:3b      # reading figures
```

Open-weights models throughout: no API keys, and the whole pipeline is
reproducible offline once the corpus is downloaded.

## Run

```bash
python collect.py --out data --per-query 15      # find and download papers
python ingest.py  --data data                    # PDFs -> chunks, tables, figures
python index.py   --data data --build            # BM25 + dense index
python claims.py  --data data --extract          # tables -> structured claims
python claims.py  --data data --report           # conflicts and divergence
```

Each stage has a check on its output:

```bash
python check_data.py --data data --stage collection
python check_data.py --data data --stage ingestion
python check_data.py --data data --stage index
python check_data.py --data data --stage claims
```

## Corpus

88 papers from arXiv, 2017–2026, collected with six queries covering
multivariate time-series classification, anomaly detection, benchmarking,
interpretability, and the UEA/UCR archives. `data/collection_meta.json`
records the queries, the date and the per-query hit counts;
`data/papers.json` records which paper each query found, so the corpus can
be rebuilt exactly.

| | |
|---|---|
| Papers | 88 |
| Text chunks | ~6,400 (~5,500 indexed) |
| Tables | 361 |
| Figure and table images | ~1,000 |
| Structured claims | ~1,050 |

## Architecture

### Retrieval: hybrid, fused by rank

BM25 and dense embeddings are run separately and merged with reciprocal rank
fusion. Scientific text needs both: BM25 matches exact model names like
`MiniRocket`, dense retrieval matches paraphrase such as
"channel-independent" against "per-variate". Fusion is rank-based, so the
incomparable scales of BM25 scores and cosine similarities need no
calibration.

Three filters keep text out of the index: reference sections (12% of chunks —
a query for a method name would otherwise match fifty citation strings),
chunks whose word spacing was lost in PDF extraction (unmatchable by BM25 and
meaningless to the embedder), and chunks under five words.

Results are capped at two chunks per paper. Without the cap, one paper filled
three of five slots: its sections repeat its own terminology and rank
together. Detecting that two papers disagree requires evidence from two
papers, so a top-k dominated by one source cannot surface a disagreement
however relevant it is.

### Structured claims

Results tables are read into (method, dataset, metric, value) records. Once
numbers are structured, "do these papers agree?" is a query rather than a
reading task.

Extraction is a single local-model call per table, not a trained pipeline.
The established approach, AxCell, is four supervised components; this is the
cheap version, so its error modes are measured rather than assumed.‚

## Reproducibility

- Python 3.14, dependencies pinned from a verified install (`pip freeze`).
- PDFs are not committed; `data/papers.json` and
  `data/collection_meta.json` are, so the corpus rebuilds by rerunning
  `collect.py`.
- Every model call is cached on disk, keyed by prompt hash, so a long run is
  restartable and results are reproducible without re-generation.
- Open-weights models only.

## Use of AI coding assistants

The code was written in dialogue with an AI assistant: I set the design and
the research framing, reviewed every change, and ran and diagnosed each
stage myself. Most of the fixes listed under Findings came from inspecting
real output and tracing the failure, not from the first draft — including
the column-interleaving problem, which no automated check caught, and the
metric-matching bug that was silently discarding every extracted claim.

## Still to do

- `tools.py`, `agent.py`, `verify.py` — the tool-calling loop and the
  evidence verifier
- `questions.yaml` — the gold question set: answerable, unanswerable,
  divergent
- `evaluate.py` — three systems (no retrieval, fixed RAG, full agent) across
  the three question classes, plus the evidence hold-out test