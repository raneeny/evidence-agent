# evidence-agent

An agentic question-answering system over the multivariate time-series
classification literature. Answers are grounded in a structured store of
claims extracted from results tables, every citation is verified
mechanically against the evidence actually retrieved, and each answer
carries an **evidence status** — `supported`, `divergent`, or `missing` —
which the agent's control flow uses to decide what to do next.

*Built for the L3S postdoc interview task, December 2026.*

## Why this design

Reported results in deep learning for time series are hard to compare across
papers: leakage, modified datasets and unclear baselines mean reported
relative performance is not easy to reproduce. A question-answering system
over this literature therefore has to handle three cases, not one: evidence
that supports an answer, evidence that is absent (abstain), and evidence
that disagrees with itself (report the range). Most RAG systems answer
fluently in all three. This one is built to tell them apart.

## Install

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:7b        # agent and claim extraction
ollama pull qwen2.5vl:3b      # reading figures
```

Open-weights models throughout, run locally with Ollama. The sizes are set
by the hardware this was built on (a MacBook Air): a 7B text model and a 3B
vision model are what fit. No API keys.

## Run

Build the corpus and the indexes:

```bash
python collect.py --out data --per-query 15    # find and download papers
python ingest.py  --data data                  # PDFs -> chunks, tables, figures
python index.py   --data data --build          # BM25 + dense index
python claims.py  --data data --extract        # tables -> structured claims
python claims.py  --data data --report         # divergence and conflicts
```

Ask one question, with any of the four systems:

```bash
python agent.py "What accuracy is reported on the EthanolLevel dataset?"
python agent.py "..." --system fixed_claims --out runs/one.json
python verify.py runs/one.json                 # audit that answer's citations
```

Run the evaluation, normally and with the answer hidden:

```bash
python evaluate.py --questions questions.yaml --out data/evaluation.json
python evaluate.py --questions questions.yaml --hold-out \
                   --out data/evaluation_holdout.json
```

Run the data analysis, over the whole store and over datasets that several
papers report:

```bash
python analysis.py --data data --out data/analysis.json
python analysis.py --data data --shared-only --out data/analysis_shared.json
```

Regenerate gold-question candidates from the claim store:

```bash
python candidates.py --data data --kind divergent --exclude 2511.02152v2
```

Check any stage's output:

```bash
python sanity_check.py --data data --stage all
# stages: collection | ingestion | index | claims | tools | agent | all
```

## Architecture

```
collect.py    arXiv search -> 88 PDFs + provenance manifest
ingest.py     column-aware text, tables, figure/table crops
index.py      BM25 + dense embeddings, fused by reciprocal rank
claims.py     results tables -> (method, dataset, metric, value)
tools.py      retrieve_text, query_claims, inspect_figure, run_python,
              search_literature
agent.py      tool-calling loop; four systems share it for comparison
verify.py     evidence status, and a mechanical audit of every citation
candidates.py gold-question stubs generated from the claim store
evaluate.py   four systems x three question classes, normal and hold-out
analysis.py   variance decomposition and a paper-grouped regression
sanity_check.py  per-stage checks, including 21 cases for the verifier
```

**Hybrid retrieval.** BM25 matches exact model names like `MiniRocket`;
dense retrieval matches paraphrase. Fusion is rank-based, so the
incomparable scales of BM25 scores and cosine similarity need no
calibration. Results are capped at two chunks per paper — without the cap
one paper filled three of five slots, and detecting that two papers disagree
requires evidence from two papers.

**Structured claims.** Results tables are read into
(method, dataset, metric, value) records by a single local-model call per
table, behind several validation layers. Once numbers are structured, "do
these papers agree?" is a query rather than a reading task.

**Agent type.** A function-calling agent with runtime control flow:
ReAct-class, but the reasoning is implicit in the tool call rather than
verbalised. With the evidence verifier wired in it belongs to the
Corrective-RAG family — a lightweight evaluator grades the evidence and
triggers a corrective action. The difference from a pipeline is where
control flow is decided: a pipeline runs a predetermined sequence, this
decides at runtime from what the previous step returned.

**Verification is mechanical.** No model judges another model's output. A
citation is checked by looking for the cited paper and page among the
records actually retrieved, and a reported value by looking for it in those
records. A judge drawn from the same family as the generator would share its
failure modes.

## Corpus

88 arXiv papers, 2017–2026, from six queries covering multivariate time
series classification, anomaly detection, benchmarking, interpretability and
the UEA/UCR archives.

| | |
|---|---|
| Papers | 88 |
| Text chunks | 6,006 (4,855 indexed, 19% filtered) |
| Tables | 361 |
| Figure and table crops | 1,021 |
| Structured claims | 1,307 (from 3,195 extracted; 59% rejected) |

## Evaluation

Eleven gold questions in three classes — 3 answerable, 4 divergent, 4
unanswerable — written against the claim store before any system was run,
never from what a system replied. The divergent questions span disagreements
from 0.075 to 0.61 wide, so behaviour can be checked against the size of the
disagreement, and come from two different pairs of source papers.

Four systems share one model, one base prompt and one cache, arranged so
that each pair differs in one thing:

| system | data access | runtime control flow |
|---|---|---|
| `llm_only` | none | no |
| `fixed_rag` | text index, one forced retrieval | no |
| `fixed_claims` | claim store, one forced query | no |
| `agent` | claim store, all five tools | yes |

| system | normal | hold-out | evidence recall | unsupported / value sentences |
|---|---|---|---|---|
| `agent` | **11/11** | 4/11 | 1.00 | 0/47 |
| `fixed_claims` | **11/11** | 4/11 | 1.00 | 0/12 |
| `fixed_rag` | 4/11 | 4/11 | 0.00 / 0.12 | 1/2 |
| `llm_only` | 4/11 | 4/11 | 0.00 | 0/0 |

*Hold-out* hides the papers holding the answer from every tool. *Evidence
recall* is the fraction of gold papers appearing in the retrieved evidence,
over the seven numeric questions.

**The structured claim store is what separates the systems, not agency.**
`fixed_claims` — one forced lookup, no choice of tool, no second step, no
corrective check — scores exactly what the full agent scores. The ablation
was built to test whether runtime tool choice was doing the work, and it is
not, on this question set. Agency would be needed for a question requiring
two different tools, or one where the first query comes back wrong and has
to be reformulated; this set contains neither, and that is the scope
condition rather than a defence.

**Text retrieval almost never returned the paper holding the answer** —
recall 0.00 on the answerable questions and 0.12 on the divergent ones,
against 1.00 for both claim-store systems. The values live in results
grids, which rank poorly as prose.

**The two text-based systems tie at 4/11 for different reasons.**
`llm_only` abstains on all eleven. `fixed_rag` abstains on the answerable
questions and answers the divergent ones confidently from the wrong source.
The unanswerable class does not discriminate — all four systems score 4/4 —
and is only meaningful read against the other two columns.

**Citation integrity.** Across 59 value-bearing sentences from the two
claim-store systems, every citation resolved to a record actually retrieved
and every reported value appeared in it. The single failure in the whole
evaluation was `fixed_rag`, which produced two numeric claims and cited
evidence it had not retrieved for one of them.

**No memorisation leak.** Under hold-out every system drops to exactly
4/11 — the four unanswerable questions — abstaining on all seven numeric
ones with nothing fabricated. All four also abstained on CIFAR-10 accuracy,
a widely published number, with the full corpus available.

## Data analysis: what the spread is made of

Accuracy claims only, after dropping datasets and methods with fewer than
three claims. Grouped two ways: the whole store, and restricted to datasets
that at least two papers report, so the regression measures cross-paper
agreement rather than dataset coverage.

| | all datasets | datasets in >=2 papers |
|---|---|---|
| claims | 1,236 | 616 |
| papers | 9 | 5 |
| datasets / methods | 139 / 59 | 41 / 24 |
| sd of reported accuracy | 0.233 | 0.249 |
| sd within a dataset | 0.124 | 0.151 |
| eta squared, between datasets | 0.717 | 0.632 |
| eta squared, between methods | 0.090 | 0.040 |
| **eta squared, method within a dataset** | **0.147** | **0.109** |
| held-out R2, dataset only | +0.028 | +0.095 |
| held-out R2, method only | -0.040 | -0.011 |
| held-out R2, dataset + method | +0.025 | +0.098 |

**Dataset difficulty dominates; method is marginal.** Which dataset a number
was measured on accounts for 63–72% of the variance in reported accuracy.
Which method produced it accounts for 4–9%.

**Within a single dataset, method explains only 11–15% of the spread.** The
remaining 85–89% is not attributable to which method was run. This supports
the system's behaviour of reporting an attributed range instead of a single
number, since no single number is representative. It also qualifies the word
"divergence": most of that spread is not methods disagreeing with each other.

**Almost nothing transfers across papers.** With whole papers held out,
dataset and method together reach R2 +0.03 on the full store and +0.10 on
datasets that several papers report. Restricting to shared datasets more than
tripled the score and it is still near zero, so the result is not an artifact
of coverage: two papers reporting on the same benchmark report systematically
different levels, and the difficulty one paper measures does not predict what
another reports. That is the comparability problem this system was built
around, measured on this corpus rather than cited from elsewhere.

**What this analysis cannot separate.** Extraction error also produces
variance attributable to nothing, and at a 59% rejection rate with visibly
noisy method strings it is a live alternative explanation for part of the
unexplained share. Distinguishing the two would need hand-annotated claims.
The restricted run also has only five papers, hence five cross-validation
folds, which is a very small number of groups for a claim about papers in
general.

The paper-grouped split is kept despite costing predictive power: tables from
one paper share a LaTeX template and an experimental protocol, so a random row
split would leak both and report a score that means nothing.

## Example outputs

**Divergent evidence — the agent reports an attributed range.**

> The reported accuracies on the EthanolLevel dataset range from 0.2600 to
> 0.8700. These values come from different papers and methods as follows:
> 0.8700 from TNC (2406.14456v1 p9), 0.8400 from SC ResNet50 (1909.09149v1
> p10), …

**The same question, `fixed_rag`** — and the reason sentence-level
verification is not enough:

> The accuracy reported on the EthanolLevel dataset is 11.32% better than
> LITE, as mentioned in (2409.02869v2 p12). However, this seems to be a
> difference in accuracy rather than the absolute accuracy.

A relative improvement reported as an absolute accuracy. The number is real,
the citation resolves, and the audit scores the sentence `supported`. Only
the evidence status over the structured store catches that the question was
not answered.

**Missing evidence — abstention rather than recall.**

> The indexed corpus does not answer what accuracy is reported on the
> PenDigits dataset.

(produced under hold-out, with the gold papers hidden from every tool)

## Reproducibility

- **Python 3.14.** `requirements.txt` holds minimum version bounds rather
  than exact pins, so pip can pick releases that have Python 3.14 wheels;
  pinning the exact versions first caused source builds to fail. Running
  `pip freeze > requirements.txt` after a successful install locks the
  verified set.
- **Every model call is cached on disk**, keyed by a hash of the complete
  prompt. A long extraction run is therefore restartable, and changing a
  prompt invalidates its cache entries automatically — stale replies from an
  earlier prompt version cannot be reused.
- **The agent runs at temperature 0**; `candidates.py` samples with a fixed
  seed; `GroupKFold` is deterministic. Re-running the evaluation or the
  analysis on the same data gives the same numbers.
- **What is committed:** `data/papers.json` (which query found each paper),
  `data/collection_meta.json` (the queries, the date, the per-query hit
  counts), `data/claims.db` (so the agent can be run without a one-hour
  extraction), `questions.yaml`, and the evaluation and analysis outputs.
  PDFs, chunks, figure crops and the index are not committed; they rebuild
  from `papers.json`.
- **What is not reproducible:** arXiv search results change over time, so
  re-running `collect.py` will not return the same 88 papers.
  `data/papers.json` is the record of the corpus actually used, and the
  pipeline can be rebuilt from it; the search itself cannot be replayed.
- **Each stage has a check** (`sanity_check.py`), including 21 cases for the
  citation verifier that run without a model or an index.

## Limitations

- **"Divergence" is not validated as a construct.** Claims are grouped by
  (dataset, metric) across methods, so legitimate method variation and
  genuine disagreement are not distinguished, and the analysis above shows
  method explains only 11–15% of the within-dataset spread. Automated
  extraction can also map different quantities onto the same metric name, so
  grouped claims are not guaranteed commensurable.
- **Agency is untested, not disproven.** The question set contains no
  question needing two tools or a reformulated query, so `fixed_claims`
  matching the agent bounds what this evaluation can say: on single-lookup
  questions, runtime control flow adds nothing.
- **The gold standard is partly circular.** Gold values for numeric
  questions come from the same extractor the agent queries, so those
  questions measure internal consistency as much as correctness.
- **Extraction coverage is the binding limit.** Only 11 of 88 papers
  produced claims, and 59% of extracted claims were rejected. The rejection
  is not random: hand-written dataset and method vocabularies decide what
  survives, so the claim store is a subsample selected by that vocabulary.
  Method strings in answers show the residue — merged column headers,
  unstripped citation markers.
- **Tool-argument fabrication.** On one question the agent filled in a
  dataset and metric the question never mentioned, checked that one cell,
  and abstained. The abstention was correct; the justification did not
  support it, and the scorer counted it correct.
- **The corrective route is only half demonstrated.** The `missing` status
  reliably produces abstention, with wording traceable to the injected
  instruction. It never routed to `search_literature` on real data.
- **Figure inspection is implemented but unevaluated.** No gold question
  exercises it, and the 3B vision model's readings are returned as a
  separate labelled field from the caption precisely because they are too
  vague to cite as values.
- **Abstention is detected crudely** — an answer reporting no number counts
  as an abstention, so vague prose is over-counted.
- **n = 11.** No confidence intervals, no significance. These are
  demonstrated failure modes, not a performance comparison.
- **One arXiv query** (`UEA archive OR UCR archive`) was added after an
  initial run showed no cross-paper overlap, so the corpus is partly
  selected on an observed outcome.
- `run_python` restricts input by source inspection. It is not a sandbox.

## Use of AI coding assistants

The code was written in dialogue with an AI assistant. I set the design and
the research framing, reviewed every change, and ran and diagnosed each
stage myself. The decisive fixes came from inspecting real output, not from
a first draft: two-column interleaving that no automated check caught; a
metric-matching bug silently discarding every extracted claim; a retry
prompt that induced fabricated claims; a placeholder in the agent's system
prompt that the model copied literally, making every citation unusable while
every metric still passed; a hold-out test that leaked the answer through a
summary line, caught by the citation audit; and a citation audit that
reported 13 formatting deviations as fabrications until each failure was
inspected individually. 