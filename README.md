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

Results tables are read into (method, dataset, metric, value) records — the
same shape the ORKG leaderboard work uses for empirical AI papers. Once
numbers are structured, "do these papers agree?" is a query rather than a
reading task.

Extraction is a single local-model call per table, not a trained pipeline.
The established approach, AxCell, is four supervised components; this is the
cheap version, so its error modes are measured rather than assumed.

## Findings

### No two papers report the same method on the same dataset

Across ~1,050 claims, 92 datasets and 62 methods, there is **not one
(method, dataset, metric) cell that two papers both report**.

This is not an extraction failure. The papers answer different questions: one
compares classification baselines (ConvTran, TST, InceptionTime, ResNet),
one compares tabular models (XGBoost, CatBoost, LightGBM), one compares
explainability methods (ante-hoc and post-hoc variants), one does
forecasting. They share datasets and metrics but almost no methods.

It is a measured instance of the comparability problem that motivated the
project.

So the system reports **divergence** — the same dataset and metric, any
method — alongside strict conflict:

```
PenDigits / accuracy    0.217 - 0.9871   (2 papers)
ERing / accuracy        0.17  - 0.9889   (3 papers)
```

Different methods should differ, so this is not a contradiction. But it is
the question a researcher actually asks, and an agent that answers
"accuracy on PenDigits is 0.9871" is confidently misleading while citing a
real source.

### Extraction needs validation, and the validation is measurable

1,812 claims came back from the model; **~1,050 were kept, 42% rejected.**
Seven validation layers, each added after observing a specific failure in
real output:

| Observed failure | Check |
|---|---|
| Headers read `Acc (x)`, not `accuracy` — exact matching discarded *every* claim | metric matched as a substring |
| A training-time column stored as accuracy (`17300`) | value rejected if out of range for its metric |
| Model returned metric names as methods — 9 fabricated claims from 3 tables | method rejected if its name is a metric |
| Genuinely transposed tables | orientation decided per table, then swapped |
| `IT` vs `InceptionTime`, `ArabicDigits` vs `SpokenArabicDigits` | alias map over UEA shorthand |
| `ResNet [23]` keyed differently from `ResNet` | citation markers stripped before keying |
| Values mis-zipped against labels: one method scoring both 0.14 and 0.992 on one dataset, and 0.003 accuracy on a 4-class problem | a table reporting one cell twice is discarded entirely |

The last check is the strongest: a table cannot report two values for one
cell, so if it does, the numbers were aligned against the wrong labels and
nothing from that table is trustworthy. 12 within-paper contradictions
remain and serve as an unsupervised estimate of residual extraction error.

### PDF parsing was the largest source of silent damage

Every automated metric — chunk counts, section coverage, table counts,
benchmark overlap — looked healthy while the body text was two columns
interleaved line by line, and some tables were sideways text extracted in
reverse (`F1Score` → `erocS1F`). No count detects that, because the text is
present and plausibly shaped. It was found by reading three chunks by eye.

Fixes: detect the column corridor from the distribution of character
positions, reconstruct reading order below pdfplumber's line grouping,
exclude rotated characters, repair words hyphenated across line breaks, and
re-tokenise lines whose word spacing was lost.

Section labels went from 66% `unknown` to 3% once section state was carried
across page boundaries — a section runs until the next heading, which is
usually several pages later.

## Limitations

- **Entity linking is a hand-written alias map** for UEA shorthand. It does
  not generalise; the principled version links against a dataset registry
  such as ORKG or Papers-with-Code.
- **Attribution is inferred for 30 claims (2.9%)**: in 2 of 17 tables,
  pdfplumber failed to recover the row-label column, so method names came
  from the caption rather than from the table. Values and datasets align
  correctly in those cases; the method attribution does not.
- **Multi-page tables** are captured as unrelated fragments.
- **Borderless tables** are missed, since detection leans on ruling lines.
- **Chunk overlap (40 of 180 words) is untuned.** The literature suggests
  overlap gives marginal recall gains while reducing precision, so this
  should be measured rather than assumed.
- **No reranker.** A cross-encoder would likely help but costs a forward
  pass per candidate on every retrieval call; it belongs in the evaluation
  as a measured option, not an assumption.
- **441 claims were dropped as "metric not a quality measure"** — a quarter
  of everything extracted. Some are genuinely not metrics; how many are
  recoverable has not been established.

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