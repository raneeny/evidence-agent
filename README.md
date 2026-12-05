# evidence-agent

An agent that answers questions about the multivariate time-series
classification literature.

Answers come from a store of claims pulled out of results tables. Every
citation is checked by code against the evidence the agent actually
retrieved. Each answer carries an **evidence status**: `supported`,
`divergent`, or `missing`. The status decides what the agent does next.

Reported results in this field are hard to compare across papers. Data
leakage, modified datasets and unclear baselines are common. So a
question-answering system needs to handle three cases, not one:

1. The evidence supports an answer. Give it, with a citation.
2. The evidence is missing. Say so. Do not guess.
3. The evidence disagrees with itself. Give the range, not one number.

Most RAG systems answer fluently in all three cases. This one is built to
tell them apart.

*Built for the L3S postdoc interview task, December 2026.*

## Deliverables

| asked for | where |
|---|---|
| Working code | this repository |
| How to run it | [Install](#install), [Run](#run) |
| Architecture and design choices | [Architecture](#architecture) |
| Example questions and outputs | [Example outputs](#example-outputs) |
| Evaluation results | [Evaluation](#evaluation), [Data analysis](#data-analysis) |

## Install

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:7b        # agent and claim extraction
ollama pull qwen2.5vl:3b      # reading figures
```

Tested with Python 3.14, torch 2.15 on MPS, sentence-transformers 6.3,
pdfplumber 0.11.11, pypdfium2 5.15, rank-bm25 0.2.2, numpy 2.5,
scikit-learn 1.9.

All models are open weights and run locally. There are no API keys. The
model sizes come from the hardware this was built on, a MacBook Air. A 7B
text model and a 3B vision model are what fit in memory.

## Run

Build the corpus and the indexes:

```bash
python collect.py --out data --per-query 15    # find and download papers
python ingest.py  --data data                  # PDFs -> chunks, tables, figures
python index.py   --data data --build          # BM25 + dense index
python claims.py  --data data --extract        # tables -> structured claims
python claims.py  --data data --report         # divergence and conflicts
```

Ask one question. Four systems are available. Then audit the answer:

```bash
python agent.py "What accuracy is reported on the EthanolLevel dataset?"
python agent.py "..." --system fixed_claims --out runs/one.json
python verify.py runs/one.json
```

Run the evaluation. Once normally, once with the answer hidden:

```bash
python evaluate.py --questions questions.yaml --out data/evaluation.json
python evaluate.py --questions questions.yaml --hold-out \
                   --out data/evaluation_holdout.json
```

Run the data analysis. Once over all claims, once over datasets that several
papers report:

```bash
python analysis.py --data data --out data/analysis.json
python analysis.py --data data --shared-only --out data/analysis_shared.json
```

Check any stage, and generate gold-question candidates:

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
ingest.py        column-aware text, tables, figure and table crops
index.py         BM25 + dense embeddings, fused by reciprocal rank
claims.py        results tables -> (method, dataset, metric, value)
tools.py         retrieve_text, query_claims, inspect_figure, run_python,
                 search_literature
agent.py         tool-calling loop; four systems share it for comparison
verify.py        evidence status, and a code check of every citation
candidates.py    gold-question candidates built from the claim store
evaluate.py      four systems x three question classes, normal and hold-out
analysis.py      variance decomposition and a paper-grouped regression
sanity_check.py  per-stage checks, including 22 cases for the verifier
```

### Collection

Six arXiv API queries, 15 hits each. They cover multivariate
classification, anomaly detection, benchmarking, interpretability, and the
UEA and UCR archives.

Downloads skip files that already exist, so a rerun is cheap. HTTP errors
retry after 3 and 6 seconds. A 404 does not retry.

`papers.json` records the exact arXiv id of every paper and which query
found it. `collection_meta.json` records the queries, the date, and the hit
count per query.

### Ingestion

`pdfplumber` reads text and tables. `pypdfium2` renders the figure and table
crops.

Four things go wrong when reading these PDFs. Each one is handled:

**Two-column reading order.** Words are grouped by their x position. The
emptiest vertical band is taken as the gutter between columns. The test uses
the **median** column occupancy, not the mean. A full-width title crosses
the gutter, and with a mean the title hides the gap. A row that crosses the
gutter with a gap under 15pt counts as full-width.

Without this, text from the two columns interleaves. Every automated check
looked healthy. The problem was found by reading three chunks by eye.

**Rotated text** is removed before extraction. Otherwise sideways tables
come out reversed.

**Section labels** carry over from one page to the next. Resetting the label
on each page left 66% of chunks labelled `unknown`. Carrying the state
across pages brought this to 3%.

**Lost word spacing.** Some PDFs produce text with no spaces between words.
A tuned `x_tolerance` reduced these chunks from 10% to 8%. The rest are
mostly author affiliations. Captions have the same problem, so caption
matching strips spacing from both sides before comparing.

Output: 6,006 chunks of 180 words with 40 words of overlap, 361 tables,
1,021 crops, 0 papers that failed to parse.

### Retrieval

Two retrievers run separately:

- **BM25** (`rank_bm25`), rebuilt at load time rather than pickled.
- **Dense embeddings** from `bge-small-en-v1.5`. 384 dimensions,
  L2-normalised, with the model's query prefix.

Their results are merged with **reciprocal rank fusion at k=60** (Cormack
et al. 2009).

*Why both.* Scientific text needs lexical and semantic matching. BM25 finds
exact names like `MiniRocket`. Dense retrieval finds paraphrase, such as
"channel-independent" against "per-variate".

*Why rank fusion.* BM25 scores and cosine similarities are on different
scales. Rank fusion only uses the position in each list, so no calibration
is needed.

*Why no stemming.* Stemming damages dataset names like `PenDigits`.

Search takes the top 50 by fusion, then keeps at most **two chunks per
paper**. Without this cap, one paper filled three of five slots. Its
sections repeat its own terms, so they rank together. To show that two
papers disagree, you need evidence from two papers.

Three filters reduce 6,006 chunks to 4,855:

| filter | why |
|---|---|
| reference sections | a method name matches fifty citation strings |
| mean word length over 14 characters | spacing is lost, so BM25 and the embedder both fail |
| fewer than five words | nothing to match |

### Claim extraction

One `qwen2.5:7b` call per candidate table, in JSON mode. A structural filter
runs first, so most tables are never sent to the model. Grids are capped at
2,500 characters and `num_predict` at 2,000.

The model returns a compact matrix: methods as rows, datasets as columns.
The first version returned one record per cell, which repeated the method,
dataset and metric names every time. That used about four times more tokens
and the JSON kept truncating halfway through an object.

Nine checks run on the output. Three matter most:

**Every name must appear in the source grid.** Names are compared after
removing all non-alphanumeric characters. This is the anti-fabrication
check. It rejected 728 of 3,195 raw claims. So 23% of raw claims named
something that was not in the table they came from.

**Table self-consistency.** If one (method, dataset, metric) appears twice
in a table with different values, the whole table is thrown away. Two
different values for the same cell means the extraction misread the grid.

**Percentage rescaling.** Bounded metrics above 1.0 are divided by 100. So
`72.4` and `0.724` become the same claim.

The other six: ordered substring matching for metric names, dataset and
method alias tables, placeholder detection, aggregate-column rejection,
decoration stripping, and a transposition check.

The metric matching is worth one note. The first version used an exact
dictionary lookup. It failed on headers like `Acc (x)` and silently threw
away every claim in the run.

Every model call is cached on disk, keyed by a hash of the whole prompt. So
a long run can be restarted, and changing a prompt invalidates its own cache
entries.

Result: 3,195 raw claims, 1,307 kept, 59% rejected.

### Tools

Five tools. Each returns `{"text": ..., "evidence": [...]}`. The text goes
to the model. The evidence records are what the citation check uses.

| tool | returns |
|---|---|
| `retrieve_text` | top-k passages with paper, page, section |
| `query_claims` | claims by dataset, method or metric, with the range |
| `inspect_figure` | a crop's caption and a vision-model reading, separately |
| `run_python` | arithmetic over claim rows |
| `search_literature` | arXiv papers that are **not** in the local index |

`query_claims` adds one instruction to its output when values for a
(dataset, metric) pair span more than 0.02 across papers: report the range
and attribute each value.

`run_python` blocks `import`, `open`, `eval`, `exec`, `__`, `getattr` and
`subprocess` by reading the source. This is listed as a limitation. It is
not claimed as security.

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

A function-calling loop. `qwen2.5:7b` at temperature 0, five tool schemas,
six steps maximum.

The model does not write out its reasoning. It emits a tool call directly.
So this is ReAct-class but not ReAct itself. With the evidence check in the
loop it belongs to the Corrective-RAG family: a small evaluator grades the
evidence and triggers a corrective action.

*Where the control flow is decided.* A pipeline runs a fixed sequence. This
decides each step from what the last step returned. That is the only
difference between the `agent` and the `fixed_claims` system below.

After each step the evidence is graded **from the records**, not from the
model's opinion of them. The correction is then appended to the last tool
result.

An earlier version sent the correction as a separate user turn. That broke
the `assistant → tool → assistant` order the chat template expects, and the
model replied with no tool call and no text at all. Each status is injected
at most once, so a question that stays divergent cannot use up the step
budget.

If the budget runs out, the model is asked once more with tools switched
off. If it still asks for a tool, the answer is recorded as empty. Producing
no answer is a different failure from producing a wrong one, and it is not
scored as an attempt.

One more note on the prompt. It tells the model to copy the citation
character for character from the tool's line. The first version showed the
shape as `(paper_id pNN)`. The model copied the words `paper_id` into every
citation. Every automated check still passed, while the answers were
unusable as evidence.

### Verification

No model judges another model's output. A judge from the same model family
would share the generator's blind spots.

`verify.py` reads each sentence of the answer. It pulls out the citations
and the reported numbers. Then it checks:

- Is the cited (paper, page) pair among the records actually retrieved?
- Does the reported number appear in those records?

Rounding of ±0.005 is allowed, and so is the percent/fraction mismatch, so
98.71 matches 0.9871.

Each sentence gets one of four labels:

| label | meaning |
|---|---|
| `supported` | cites evidence, and nothing failed |
| `unsupported` | a citation is unreadable or absent, or a value is not in the evidence |
| `unattributed` | the value is in the evidence, but the sentence cites nothing |
| `no claim` | prose with no number and no citation |

Separately, `evidence_status` grades the evidence as `missing`, `divergent`
(a (dataset, metric) group spanning more than 0.02), or `supported`. That
status is what drives the loop.

## Corpus

| | |
|---|---|
| Papers | 88 (arXiv, 2017–2026) |
| Text chunks | 6,006 (4,855 indexed, 19% filtered) |
| Tables | 361 |
| Figure and table crops | 1,021 |
| Structured claims | 1,307 (from 3,195 extracted; 59% rejected) |

## Evaluation

Eleven gold questions in three classes: 3 answerable, 4 divergent, 4
unanswerable.

Every question was written against the claim store **before** any system was
run. None was written by looking at what a system replied. The four
divergent questions span disagreements from 0.075 to 0.61 wide, and come
from two different pairs of source papers.

### Retrieval quality

How often does text search return the paper that holds the answer? Measured
over the 7 numeric questions, which have 11 gold papers in total.

| k | no cap | per_paper=2 |
|---|---|---|
| 1 | 0.09 | 0.09 |
| 5 | 0.09 | 0.09 |
| 10 | 0.09 | 0.09 |
| 20 | 0.09 | 0.09 |
| 50 | 0.27 | 0.45 |

Three things follow from this.

**A bigger k does not fix it.** Only 1 of 11 gold papers is in the top 5.
More than half never appear at all, even at k=50. So this is not a ranking
problem that a longer candidate list would solve.

**Recall is flat from k=1 to k=20.** A gold paper is either found at rank 1
or not found at all. When the question matches a paper's prose, it matches
strongly. When the answer exists only inside a results grid, prose matching
never finds it.

**The per-paper cap helps recall.** At k=50 it raises recall from 0.27 to
0.45. The cap was added for source diversity, so that two papers can be
compared. It also improves paper-level recall, because without it a few
papers fill the whole list.

**What ranks instead.** For the EthanolLevel question, the top 10 chunks are
of three kinds:

1. Generic results prose. Sections called "experimental setup" or
   "experimental results". They contain the words accuracy and dataset, but
   no EthanolLevel number.
2. A near-miss dataset name: "results for the ethanol concentration
   detection". EthanolConcentration is a different dataset.
3. A table of **relative** improvements: "datasets where Inception beats
   LITE by more than 10% of accuracy".

That third chunk is the one `fixed_rag` used. It holds differences between
methods, not absolute values. That is why the answer reported 11.32% as the
accuracy. The failure was not a bad choice among candidate values. There
were no absolute values in the retrieved text at all.

**Why the gold papers do not rank.** Their EthanolLevel values sit inside
large numeric grids. The dataset name appears once among a hundred digits.
BM25 scores one term in a long chunk very low. The embedding of a wall of
numbers carries almost no meaning. Neither retriever can find it.

This is the measured reason the claim store exists.

### Four systems

The systems are arranged so that each pair differs in one thing only.

| system | data access | runtime control flow |
|---|---|---|
| `llm_only` | none | no |
| `fixed_rag` | text index, one forced retrieval | no |
| `fixed_claims` | claim store, one forced query | no |
| `agent` | claim store, all five tools | yes |

So `fixed_rag` against `fixed_claims` measures what the claim store is
worth. `fixed_claims` against `agent` measures what runtime control flow is
worth.

| system | normal | hold-out | gold-paper recall@5 | unsupported / value sentences |
|---|---|---|---|---|
| `agent` | **11/11** | 4/11 | 1.00 | 0/47 |
| `fixed_claims` | **11/11** | 4/11 | 1.00 | 0/12 |
| `fixed_rag` | 4/11 | 4/11 | 0.00 / 0.12 | 1/2 |
| `llm_only` | 4/11 | 4/11 | 0.00 | 0/0 |

*Hold-out* hides the papers that hold the answer from every tool. It is
implemented **inside** the tools, which filter their data before building
their text. An earlier version filtered the finished text instead. That left
`query_claims`' summary line in place, which states the range over the rows
it had just removed. The agent read the answer off that header, and the test
reported a leak that did not exist.

### What the results mean

**The claim store is what separates the systems. Not agency.**
`fixed_claims` has one forced lookup, no choice of tool, no second step and
no corrective check. It scores exactly what the full agent scores.

This ablation was built to test whether runtime tool choice was doing the
work. It is not, on this question set. Agency would be needed for a question
that requires two different tools, or one where the first query comes back
wrong and has to be rewritten. This set has neither.

**Text search cannot answer these questions.** Recall@5 is 0.00 on the
answerable questions and 0.12 on the divergent ones. Both claim-store
systems reach 1.00. The values live in results grids, and grids do not rank
as prose.

**The two text-based systems tie at 4/11, for different reasons.**
`llm_only` abstains on all eleven, so it is honest and useless. `fixed_rag`
abstains on the three answerable questions and answers all four divergent
ones confidently from the wrong source. The same score, two different
failure modes. The per-class rows show it.

**The unanswerable class does not separate the systems.** All four score
4/4. It only means something read next to the answerable column, where
`llm_only` and `fixed_rag` score 0/3. Abstaining on everything is not
calibration. It is silence.

**No fabricated citations from the claim-store systems.** Across 59
value-bearing sentences, every citation resolved to a record that was
actually retrieved, and every reported number appeared in it. The one
failure in the whole evaluation was `fixed_rag`: it produced two numeric
claims and cited evidence it had not retrieved for one of them.

**No memorisation leak.** Under hold-out every system drops to exactly 4/11,
the four unanswerable questions. All seven numeric questions are abstained,
with nothing fabricated. All four systems also abstained on CIFAR-10
accuracy, a widely published number, with the full corpus available. So the
abstentions are not luck.

## Data analysis

The system groups claims by (dataset, metric) and reports the spread as
divergence. That assumes the spread is worth reporting. This analysis asks
what the spread is actually made of.

Accuracy claims only. Datasets and methods with fewer than three claims are
dropped. Two groupings: all claims, and claims on datasets that at least two
papers report.

The regression is ridge on one-hot dataset and method. It is scored with
**whole papers held out**, never split across folds. Tables from one paper
share a template and an experimental protocol, so a random row split would
leak both and report a score that means nothing.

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

**Dataset difficulty dominates. Method is marginal.** Which dataset a number
was measured on explains 63–72% of the variance. Which method produced it
explains 4–9%. This is expected: these benchmarks differ a lot in
difficulty.

**Within one dataset, the method explains only 11–15% of the spread.** So
85–89% of the spread inside a dataset is not explained by which method was
run.

This cuts two ways, and both go in the report.

It supports the system's behaviour. If no single method explains the spread,
then no single number is representative, and reporting an attributed range
is the right answer.

It also weakens the word "divergence". Most of that spread is not methods
disagreeing with each other. It is something the claim store cannot name.

**Almost nothing transfers across papers.** With whole papers held out,
dataset and method together reach R2 +0.03 over all claims and +0.10 on
shared datasets.

Restricting to shared datasets more than tripled the score, and it is still
near zero. So this is not just an artifact of coverage. Two papers reporting
on the same benchmark report systematically different levels. The difficulty
one paper measures does not predict what another paper reports.

That is the comparability problem this system was built around, measured on
this corpus instead of cited from someone else's review.

**What this analysis cannot separate.** Extraction error also creates
variance that nothing explains. With 59% of claims rejected and visibly
noisy method strings, extraction error is a live alternative explanation for
part of the unexplained share. Separating the two would need hand-checked
claims. The restricted run also has only five papers, so only five folds.

## Example outputs

**Divergent evidence. The agent reports an attributed range.**

> The reported accuracies on the EthanolLevel dataset range from 0.2600 to
> 0.8700. These values come from different papers and methods as follows:
> 0.8700 from TNC (2406.14456v1 p9), 0.8400 from SC ResNet50 (1909.09149v1
> p10), …

**The same question, `fixed_rag`.** This is why checking sentences is not
enough:

> The accuracy reported on the EthanolLevel dataset is 11.32% better than
> LITE, as mentioned in (2409.02869v2 p12). However, this seems to be a
> difference in accuracy rather than the absolute accuracy.

A relative improvement is reported as an absolute accuracy. The number is
real. The citation resolves. The sentence audit labels it `supported`. Only
the evidence status over the claim store catches that the question was not
answered.

**Missing evidence. The agent abstains instead of recalling.**

> The indexed corpus does not answer what accuracy is reported on the
> PenDigits dataset.

(produced under hold-out, with the gold papers hidden from every tool)

**Figure inspection. Returned as interpretation, never as evidence.**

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

The 3B model reads the structure correctly. Every method and dataset name is
right. It reports **no values at all**. And it invents three acronym
expansions: GTN is a Gated Transformer Network, FCN is Fully Convolutional,
TWIESN is a Time Warping Invariant Echo State Network.

So the caption and the reading are returned as two separate labelled fields.
The reading is never cited as a value. The citation check would reject it
anyway, because the numbers are not in the evidence record. Figures are used
to find out **what** a table reports. The numbers come from `query_claims`.

## Limitations

Split into two groups: what the method does not establish, and what the
measurements cannot separate. Each one says what would be needed to fix it.

### What the method does not establish

**The central idea is not validated.** Claims are grouped by (dataset,
metric) across methods. So legitimate differences between methods and real
disagreement between papers are not separated. The analysis above shows
method explains only 11–15% of the within-dataset spread.

*To fix:* group by (dataset, metric, protocol). That needs the experimental
setup extracted as well as the numbers, which is a much harder extraction
task.

**Metric names may not be comparable.** Automated extraction can map two
different quantities onto one metric name. Two claims labelled `accuracy`
are not guaranteed to measure the same thing.

*To fix:* extract the metric definition from the paper's text, not just the
column header.

**Agency is untested, not disproven.** `fixed_claims` matches the agent, so
on single-lookup questions runtime control flow adds nothing. The `missing`
status reliably produces abstention, but it never routed to
`search_literature` on real data.

*To fix:* add a question class that needs two tools, or where the first
query must come back wrong.

**The agent fabricated tool arguments once.** On one question it filled in a
dataset and a metric the question never mentioned, checked that one cell,
and abstained. The answer was right. The justification did not support it,
and the scorer counted it correct.

*To fix:* reject tool arguments that do not appear in the question, and
score the trace as well as the answer.

### What the measurements cannot separate

**The gold standard is partly circular.** Gold values come from the same
extractor the agent reads. So the numeric questions measure internal
consistency as much as correctness.

*To fix:* hand-check a random sample of claims against the PDFs. This is the
single most useful missing measurement in the project.

**Extraction coverage is the binding limit.** Only 11 of 88 papers produced
claims, and 59% of extracted claims were rejected. The rejection is not
random: hand-written dataset and method vocabularies decide what survives.
So the claim store is a subsample selected by that vocabulary. The residue
shows in the answers, as merged column headers and unstripped citation
markers. One negative accuracy also survives the range check, which only
tests the upper bound.

*To fix:* learn the table filter from labelled tables instead of hand-coding
it, and make the range check two-sided.

**Abstention is detected crudely.** An answer that reports no number counts
as an abstention. So vague prose is counted as abstaining.

*To fix:* score abstention from the evidence status and the trace, not from
the text.

**n = 11.** No confidence interval and no significance claim is possible.
These results are demonstrated failure modes, not a performance comparison.

**Figures are not evaluated.** No gold question exercises `inspect_figure`,
so its contribution to answers is shown but not measured.

**The corpus is partly selected on an observed outcome.** One arXiv query
(`UEA archive OR UCR archive`) was added after an early run showed no
cross-paper overlap. Also, re-running `collect.py` will not return the same
88 papers, because arXiv search results change over time. `papers.json`
records the exact ids that were used.

**`run_python` is not a sandbox.** It filters the source string. That is a
limitation, not a security claim.

## Use of AI coding assistants

The code was written in dialogue with an AI assistant. I set the design and
the research framing, reviewed every change, and ran and diagnosed every
stage myself.

The decisive fixes came from looking at real output, not from a first draft:

- Two-column text interleaving, which no automated check caught.
- A metric-matching bug that silently threw away every extracted claim.
- A retry prompt that caused fabrication. It invented `MethodA` and
  `Dataset2` with values exactly 0.0 and 1.0. Those matched across papers
  and produced 46 conflicts that did not exist.
- A placeholder in the agent's system prompt that the model copied
  literally, making every citation unusable while every metric still passed.
- A hold-out test that leaked the answer through a summary line.
- A citation audit that reported 13 formatting differences as fabrications,
  until each failure was inspected one by one.
