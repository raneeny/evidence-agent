# evidence-agent

An agentic question-answering system over the multivariate time-series
classification literature. Answers are grounded in a structured store of
claims extracted from results tables, every citation is verified
mechanically against the evidence actually retrieved, and each answer
carries an **evidence status** — `supported`, `divergent`, or `missing` —
which the agent's control flow uses to decide what to do next.

Reported results in this literature are hard to compare across papers:
leakage, modified datasets and unclear baselines mean reported relative
performance is not easy to reproduce. So the system has to handle three
cases, not one: evidence that supports an answer, evidence that is absent
(abstain), and evidence that disagrees with itself (report the range).

*Built for the L3S postdoc interview task, December 2026.*

## Deliverables

| asked for | where |
|---|---|
| Working code | this repository; `python agent.py "..."` after Install and Run |
| How to run it | [Install](#install) and [Run](#run) |
| Architecture and design choices | [Architecture](#architecture) |
| Example questions and outputs | [Example outputs](#example-outputs) |
| Evaluation results | [Evaluation](#evaluation) and [Data analysis](#data-analysis-what-the-spread-is-made-of) |

## Install

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:7b        # agent and claim extraction
ollama pull qwen2.5vl:3b      # reading figures
```

Verified stack: Python 3.14, torch 2.15 with MPS, sentence-transformers 6.3,
pdfplumber 0.11.11, pypdfium2 5.15, rank-bm25 0.2.2, numpy 2.5,
scikit-learn 1.9. Open weights throughout, no API keys. Model sizes are set
by the hardware this was built on — a MacBook Air — so a 7B text model and a
3B vision model are what fit.

## Run

```bash
python collect.py --out data --per-query 15    # find and download papers
python ingest.py  --data data                  # PDFs -> chunks, tables, figures
python index.py   --data data --build          # BM25 + dense index
python claims.py  --data data --extract        # tables -> structured claims
python claims.py  --data data --report         # divergence and conflicts
```

Ask one question with any of the four systems, and audit the answer:

```bash
python agent.py "What accuracy is reported on the EthanolLevel dataset?"
python agent.py "..." --system fixed_claims --out runs/one.json
python verify.py runs/one.json
```

Evaluation, normally and with the answer hidden:

```bash
python evaluate.py --questions questions.yaml --out data/evaluation.json
python evaluate.py --questions questions.yaml --hold-out \
                   --out data/evaluation_holdout.json
```

Data analysis, over the whole store and over datasets several papers report:

```bash
python analysis.py --data data --out data/analysis.json
python analysis.py --data data --shared-only --out data/analysis_shared.json
```

Per-stage checks, and gold-question candidates from the store:

```bash
python sanity_check.py --data data --stage all
# stages: collection | ingestion | index | claims | tools | agent | all
python candidates.py --data data --kind divergent 
```

## Architecture
```mermaid
flowchart LR
    A["arXiv API<br/>6 queries x 15"] -->|collect.py| B["88 PDFs<br/>+ provenance manifest"]
    B -->|ingest.py| C["6,006 text chunks<br/>180 words / 40 overlap"]
    B -->|ingest.py| D["361 tables"]
    B -->|ingest.py| E["1,021 figure and<br/>table crops"]
    C -->|index.py| F["BM25 + bge-small<br/>4,855 indexed, RRF k=60"]
    D -->|claims.py| G["claims.db<br/>1,307 claims"]
    F --> H["tools.py"]
    G --> H
    E --> H
    H --> I["agent.py"]
    I --> J["verify.py"]
```

```
collect.py       arXiv search -> 88 PDFs + provenance manifest
ingest.py        column-aware text, tables, figure/table crops
index.py         BM25 + dense embeddings, fused by reciprocal rank
claims.py        results tables -> (method, dataset, metric, value)
tools.py         retrieve_text, query_claims, inspect_figure, run_python,
                 search_literature
agent.py         tool-calling loop; four systems share it for comparison
verify.py        evidence status, and a mechanical audit of every citation
candidates.py    gold-question stubs generated from the claim store
evaluate.py      four systems x three question classes, normal and hold-out
analysis.py      variance decomposition and a paper-grouped regression
sanity_check.py  per-stage checks, including 22 cases for the verifier
```

### Collection

Six arXiv API queries covering multivariate classification, anomaly
detection, benchmarking, interpretability and the UEA/UCR archives, 15 hits
each. Downloading a file again does not change the outcome; HTTP failures retry at 3s and 6s but 404s do
not (a `requests.Response` is falsy on an error status, so the obvious
`if error.response` retried every 404 three times — it has to be
`is not None`). `papers.json` records which query found each paper, so the
corpus is rebuildable; `collection_meta.json` records the queries, the date
and per-query hit counts.

### Ingestion

`pdfplumber` for text and tables, `pypdfium2` for figure crops. Four things
PDF extraction gets wrong on these papers, each handled explicitly:

- **Two-column reading order.** Words are binned by x-position and the
  sparsest vertical band is taken as the gutter, using the **median**
  occupancy rather than the mean — a full-width title crosses the corridor
  and a mean-based test is masked by it. Rows that span the gutter with a
  gap under 15pt are treated as full-width. Without this, paragraphs from
  the two columns interleave; every automated metric was healthy and the
  problem was found by reading three chunks by eye.
- **Rotated text** is excluded before extraction, or sideways tables come
  out reversed.
- **Section labels** carry across page boundaries. Resetting per page left
  66% of chunks labelled `unknown`; threading the state took it to 3%.
- **Lost word spacing.** An adaptive `x_tolerance` took spaceless chunks
  from 10% to 8%; the rest are mostly author affiliations, and captions are
  matched on a spacing-stripped form for the same reason.

Output: 6,006 chunks of 180 words with 40 overlap, 361 tables, 1,021 figure
and table crops, 0 papers unparsed.

### Retrieval

BM25 (`rank_bm25`, rebuilt at load rather than pickled) and dense
embeddings from `bge-small-en-v1.5` — 384 dimensions, L2-normalised, with
the model's query prefix — run separately and merged by **reciprocal rank
fusion at k=60** (Cormack et al. 2009). Fusion is rank-based, so the
incomparable scales of BM25 scores and cosine similarity need no
calibration. Scientific text needs both: BM25 matches exact model names
like `MiniRocket`, dense retrieval matches paraphrase. Tokenisation is
deliberately unstemmed, to protect names like `PenDigits`.

Search takes the top 50 by fusion and caps results at **two chunks per
paper**. Without the cap one paper filled three of five slots — its sections
repeat its own terminology and rank together — and detecting that two papers
disagree requires evidence from two papers.

Three filters take 6,006 chunks to 4,855: reference sections (a query for a
method name otherwise matches fifty citation strings), chunks whose mean
word length exceeds 14 characters (word spacing lost, unmatchable by BM25
and meaningless to the embedder), and chunks under five words.

### Claim extraction

One `qwen2.5:7b` call per candidate table, in JSON mode, with a structural
pre-filter so most tables are never sent. Grids are capped at 2,500
characters and `num_predict` at 2,000. Output is a compact matrix format —
methods as rows, datasets as columns — rather than one record per cell,
which cut tokens by about 75% and stopped JSON truncating mid-object.

Nine validation layers, of which three matter most:

- **Every extracted name must occur in the source grid**, after stripping
  non-alphanumerics. This is the anti-fabrication check, and it rejected
  728 of 3,195 raw claims — 23% named something that was not in the table
  they were extracted from.
- **Table self-consistency:** if one (method, dataset, metric) appears twice
  with different values, the whole table is discarded.
- **Percentage rescaling:** bounded metrics above 1.0 are divided by 100, so
  `72.4` and `0.724` become the same claim.

Plus ordered substring matching for metric names (an exact dict lookup
failed on `Acc (x)` and silently discarded every claim), dataset and method
alias tables, placeholder detection, aggregate-column rejection, decoration
stripping, and a transposition check. Every model call is cached on disk by
prompt hash, so a long run is restartable and a prompt change invalidates
its own cache.

Result: 3,195 raw claims, 1,307 kept, 59% rejected.

### Tools

Five, each returning `{"text": ..., "evidence": [...]}` so the agent's
citations can be checked against records rather than prose:

| tool | what it returns |
|---|---|
| `retrieve_text` | top-k passages with paper, page, section |
| `query_claims` | structured claims by dataset/method/metric, with the range |
| `inspect_figure` | a crop's caption and a vision-model reading, separately |
| `run_python` | arithmetic over claim rows |
| `search_literature` | arXiv papers *not* in the local index |

`query_claims` appends a behavioural instruction when values for one
(dataset, metric) span more than 0.02 across papers: report the range and
attribute each value. `run_python` blocks `import`, `open`, `eval`, `exec`,
`__`, `getattr` and `subprocess` by source inspection — it is listed as a
limitation, not claimed as security.

### The agent
```mermaid
flowchart TD
    Q["question"] --> M["qwen2.5:7b<br/>function calling, temp 0, max 6 steps"]
    M -->|"tool call"| T["retrieve_text · query_claims · inspect_figure<br/>run_python · search_literature<br/>each returns text + evidence records"]
    T --> S{"evidence_status<br/>computed from the records,<br/>not from the model"}
    S -->|"missing"| N1["inject: search further,<br/>or say the corpus does not answer"]
    S -->|"divergent"| N2["inject: report the range,<br/>attribute each value"]
    S -->|"supported"| M
    N1 --> M
    N2 --> M
    M -->|"no tool call"| A["answer"]
    A --> V["verify.py<br/>every citation and value checked<br/>against the retrieved records"]
```

A function-calling loop: `qwen2.5:7b` at temperature 0, five tool schemas,
six steps maximum. Reasoning is implicit in the tool call rather than
verbalised, so this is ReAct-class but not ReAct proper. With the evidence
verifier in the loop it belongs to the Corrective-RAG family — a lightweight
evaluator grades the evidence and triggers a corrective action.

After each step the evidence is graded from the **records**, not from the
model's opinion of them, and the correction is appended to the last tool
result. It was originally sent as a separate user turn, which broke the
`assistant → tool → assistant` sequence the chat template expects and made
the model return neither a tool call nor any text. Each status is injected
at most once, so a stubbornly divergent question cannot consume the step
budget.

If the budget runs out, the model is asked once more with tools forbidden.
If it still wants a tool, the answer is recorded as empty — producing no
answer is a different failure from producing a wrong one and is not scored
as an attempt.

The system prompt tells the model to copy the citation character for
character from the tool's line. It originally showed the shape as
`(paper_id pNN)`, and the model copied the words `paper_id` literally into
every citation; every automated metric passed while the answers were
unciteable.

### Verification

No model judges another model's output: a judge from the generator's own
family would share its blind spots. `verify.py` parses each sentence's
citations and reported values, and checks the paper and page against the
`(paper, page)` pairs actually retrieved and the numbers against the values
in those records, allowing rounding (±0.005) and the percent/fraction
mismatch. A sentence is `supported`, `unsupported` (unreadable or absent
citation, or a value not in the evidence), `unattributed` (traceable value,
no citation) or `no claim`.

Separately, `evidence_status` grades the evidence as `missing`, `divergent`
(a (dataset, metric) group spanning more than 0.02) or `supported`, and that
status drives the loop.

## Corpus

| | |
|---|---|
| Papers | 88 (arXiv, 2017–2026) |
| Text chunks | 6,006 (4,855 indexed, 19% filtered) |
| Tables | 361 |
| Figure and table crops | 1,021 |
| Structured claims | 1,307 (from 3,195 extracted; 59% rejected) |

## Evaluation

Eleven gold questions in three classes — 3 answerable, 4 divergent, 4
unanswerable — written against the claim store before any system was run,
never from what a system replied. The divergent questions span disagreements
from 0.075 to 0.61 wide and come from two different pairs of source papers.

Four systems share one model, one base prompt and one cache, arranged so
each pair differs in one thing:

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

*Hold-out* hides the papers holding the answer from every tool. It is
implemented **inside** the tools, which filter their data before building
their text: an earlier version filtered the finished output text and left
`query_claims`' summary line in place, which states the range over the rows
it had just removed, so the agent read the answer off the header and the
test reported a leak that did not exist.

**The structured claim store is what separates the systems, not agency.**
`fixed_claims` — one forced lookup, no choice of tool, no second step, no
corrective check — scores exactly what the full agent scores. The ablation
was built to test whether runtime tool choice was doing the work, and it is
not, on this question set. Agency would be needed for a question requiring
two tools, or one where the first query comes back wrong and has to be
reformulated; this set contains neither.

**Text retrieval almost never returned the paper holding the answer** —
recall 0.00 on the answerable questions and 0.12 on the divergent ones,
against 1.00 for both claim-store systems. The values live in results grids,
which rank poorly as prose.

**The two text-based systems tie at 4/11 for different reasons.**
`llm_only` abstains on all eleven. `fixed_rag` abstains on the answerable
questions and answers the divergent ones confidently from the wrong source.
The unanswerable class does not discriminate — all four score 4/4 — and is
only meaningful read against the other columns.

**Citation integrity.** Across 59 value-bearing sentences from the two
claim-store systems, every citation resolved to a record actually retrieved
and every reported value appeared in it. The single failure in the whole
evaluation was `fixed_rag`, which produced two numeric claims and cited
evidence it had not retrieved for one of them.

**No memorisation leak.** Under hold-out every system drops to exactly 4/11,
abstaining on all seven numeric questions with nothing fabricated. All four
also abstained on CIFAR-10 accuracy, a widely published number, with the
full corpus available.

## Data analysis: what the spread is made of

Accuracy claims only, after dropping datasets and methods with fewer than
three claims. Two groupings: the whole store, and datasets that at least two
papers report — so the regression measures cross-paper agreement rather than
dataset coverage. The regression is ridge on one-hot dataset and method,
scored with **whole papers held out**, never split across folds, because
tables from one paper share a template and a protocol and a random row split
would leak both.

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
reporting an attributed range rather than one number, since no single number
is representative. It also qualifies the word "divergence": most of that
spread is not methods disagreeing with each other.

**Almost nothing transfers across papers.** With whole papers held out,
dataset and method together reach R2 +0.03 on the full store and +0.10 on
shared datasets. Restricting to shared datasets more than tripled the score
and it is still near zero, so this is not an artifact of coverage: two papers
reporting on the same benchmark report systematically different levels. That
is the comparability problem this system was built around, measured on this
corpus rather than cited from elsewhere.

**What the analysis cannot separate.** Extraction error also produces
variance attributable to nothing, and at a 59% rejection rate with visibly
noisy method strings it is a live alternative explanation for part of the
unexplained share. Distinguishing the two would need hand-annotated claims.
The restricted run has only five papers, hence five folds.

## Example outputs

**Divergent evidence — an attributed range.**

> The reported accuracies on the EthanolLevel dataset range from 0.2600 to
> 0.8700. These values come from different papers and methods as follows:
> 0.8700 from TNC (2406.14456v1 p9), 0.8400 from SC ResNet50 (1909.09149v1
> p10), …

**The same question, `fixed_rag`** — why sentence-level verification is not
enough:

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

(under hold-out, with the gold papers hidden from every tool)

**Figure inspection — returned as interpretation, never as evidence.**

> Table from 2103.14438v1 p3.
>
> Caption (the paper's words):
> TestaccuracyofGTNandotherbenchmarkmodelson13multivariatetimeseriesdataset
>
> Vision model reading: This table reports the performance of various
> methods on a set of datasets. The methods listed in the table are: MLP,
> FCN (Fully Connected Network), ResNet, Encoder, MCNN, t-LeNet, MCDCNN,
> Time-CNN, TWIESN (Time-Weighted Intra-Event Sequence Network), GTN
> (Generalized Time Series). The table shows the accuracy or performance
> metrics for each method on different datasets, such as AUSLAN,
> ArabicDigits, CMUSubject1, CharacterTrajectories, ECG, JapaneseVowels,
> KickvsPunch, Libras, NetFlow, UWave, Wafer, WalkvsRun, and PEMS.

The 3B model reads the structure correctly — every method and dataset name
is right — reports **no values at all**, and invents three acronym
expansions: GTN is a Gated Transformer Network, FCN is Fully Convolutional,
TWIESN is a Time Warping Invariant Echo State Network. So the caption and
the reading are returned as separate labelled fields, the reading is never
cited as a value, and the citation audit would reject it anyway. Figures
identify *what* a table reports; numbers come from `query_claims`.


## Limitations

- **The central construct is not validated.** Claims are grouped by
  (dataset, metric) across methods, so method variation and genuine
  disagreement are not distinguished — and the analysis above shows method
  explains only 11–15% of the within-dataset spread. Extraction can also map
  different quantities onto one metric name, so grouped claims are not
  guaranteed commensurable.
- **Agency is untested, not disproven.** No question in the set needs two
  tools or a reformulated query, so `fixed_claims` matching the agent bounds
  the claim to this: on single-lookup questions, runtime control flow adds
  nothing. The `missing` status reliably produces abstention, but never
  routed to `search_literature` on real data.
- **The gold standard is partly circular.** Gold values come from the same
  extractor the agent queries, so numeric questions measure internal
  consistency as much as correctness. Abstention is detected crudely — an
  answer reporting no number counts as abstaining — and n = 11 supports no
  confidence interval or significance claim.
- **Extraction coverage is the binding limit.** 11 of 88 papers produced
  claims and 59% of extracted claims were rejected, by hand-written
  vocabularies rather than at random, so the store is a subsample selected by
  that vocabulary. The residue shows in method strings — merged column
  headers, unstripped citation markers — and one negative accuracy survives
  the range check.
- **Figures identify structure, not values.** The vision model names methods
  and datasets correctly, reports no numbers and fabricates acronym
  expansions. No gold question exercises it.
- **The agent fabricated tool arguments once** — filling in a dataset and
  metric the question never mentioned, checking that one cell, and
  abstaining. The right answer with a justification that does not support it,
  scored correct.
- **The corpus is partly selected on an observed outcome.** One arXiv query
  (`UEA archive OR UCR archive`) was added after an initial run showed no
  cross-paper overlap. Separately, `run_python` restricts input by source
  inspection and is not a sandbox.

## Use of AI coding assistants

The code was written in dialogue with an AI assistant. I set the design and
the research framing, reviewed every change, and ran and diagnosed each
stage myself. The decisive fixes came from inspecting real output, not from a
first draft: two-column interleaving that no automated check caught; a
metric-matching bug silently discarding every extracted claim; a retry
prompt that induced fabricated claims, inventing `MethodA` and `Dataset2`
with values exactly 0.0 and 1.0 which then matched across papers and
manufactured 46 conflicts that did not exist; a placeholder in the agent's
system prompt that the model copied literally; a hold-out test that leaked
the answer through a summary line; and a citation audit that reported 13
formatting deviations as fabrications until each failure was inspected
individually.
