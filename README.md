# evidence-agent

An agent that answers questions about the multivariate time-series
classification literature.

Numeric answers come from a store of claims pulled out of results tables.
Text answers come from a hybrid text index. Figure answers come from
rendered crops read by a vision model. The agent picks the tool per
question. Every citation is then checked by code against the evidence the
agent actually retrieved.

Each answer carries an **evidence status**: `supported`, `divergent`, or
`missing`. The status decides what the agent does next.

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

## Headline results

| system | data access | tool choice | normal | hold-out | right tool |
|---|---|---|---|---|---|
| `agent` | all five tools | yes | **14/15** | 4/15 | **10/11** |
| `fixed_claims` | claim store only | no | 11/15 | 4/15 | 7/11 |
| `fixed_rag` | text index only | no | 7/15 | 4/15 | 2/11 |
| `llm_only` | none | no | 4/15 | 4/15 | 0/11 |

- No fixed pipeline answers both numeric and text questions. Only the agent
  does, because it picks the tool per question.
- Text search returns the paper holding a tabulated answer 1 time in 11.
- Across 48 value-bearing sentences the agent produced, every citation
  resolved to a record it had really retrieved.
- Under hold-out every system drops to the four unanswerable questions.
  Nothing is recited from memory.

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
evaluate.py      four systems x five question classes, normal and hold-out
analysis.py      variance decomposition and a paper-grouped regression
sanity_check.py  per-stage checks, including 23 cases for the verifier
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

*Why both.* BM25 finds exact names like `MiniRocket`. Dense retrieval finds
paraphrase, such as "channel-independent" against "per-variate".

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

Every model call is cached on disk, keyed by a hash of the whole prompt
**and the tool schemas**. So a long run can be restarted, and changing
either a prompt or a tool description invalidates its own cache entries.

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
difference between the `agent` and the `fixed_claims` system.

After each step the evidence is graded **from the records**, not from the
model's opinion of them. The correction is then appended to the last tool
result.

An earlier version sent the correction as a separate user turn. That broke
the `assistant → tool → assistant` order the chat template expects, and the
model replied with no tool call and no text at all. Each status is injected
at most once, so a question that stays divergent cannot use up the step
budget.

If the budget runs out, the model is asked once more with tools switched
off, and told to use only what the tools returned. An earlier version of
that fallback just said "give your final answer now", and the model
answered a definition question from its own memory with no tool call at all.

Two notes on the prompt, both found by measurement:

The prompt tells the model to copy the citation character for character from
the tool's line. The first version showed the shape as `(paper_id pNN)`. The
model copied the words `paper_id` into every citation. Every automated check
still passed, while the answers were unusable as evidence.

The prompt also had to say which tool is for what, and that at least one
tool must be called before answering. Without that, the model answered text
questions from memory and never reached for the text index.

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

**The check is tested on planted fabrications.** `sanity_check.py --stage
agent` runs 23 cases with no model and no index. Four of them plant a
failure and require it to be caught: a fabricated citation, the right paper
with the wrong page, a fabricated value, and an unreadable citation shape.
So a result of zero unsupported sentences means something, because the check
is proven able to fire.

**The check was corrected twice**, both times after looking at what it
flagged. Version 1 flagged 13 sentences. All 13 were real citations written
without parentheses, with the right paper, page and value. Version 2 flagged
1 sentence: it had a working citation plus a bare paper name in the prose.
Version 3 flags 0 on this question set. Both corrections were rules, not
exceptions. But both moved the number in the direction that flatters the
system, so read it with that in mind.

## Corpus

| | |
|---|---|
| Papers | 88 (arXiv, 2017–2026) |
| Text chunks | 6,006 (4,855 indexed, 19% filtered) |
| Tables | 361 |
| Figure and table crops | 1,021 |
| Structured claims | 1,307 (from 3,195 extracted; 59% rejected) |

## Evaluation

### The question set

15 questions in five classes. Every question was written against the corpus
**before** any system was run. None was written by looking at what a system
replied.

| class | n | correct means |
|---|---|---|
| answerable | 3 | reports the one value in the store |
| divergent | 4 | reports both ends of the range, not one number |
| unanswerable | 4 | abstains |
| prose | 2 | cites a paper whose text answers the question |
| figure | 2 | cites the paper whose figure or table image answers it |

The four divergent questions span disagreements from 0.075 to 0.61 wide, and
come from two different pairs of source papers. The unanswerable ones ask
for a metric never extracted, a dataset outside the field, and a method not
in the corpus.

Prose and figure questions are scored by citation, not by value. There is no
number to check, and the vision model does not read values, so the test is
whether the answer points at the right paper.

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

**A bigger k does not fix it.** Only 1 of 11 gold papers is in the top 5.
More than half never appear at all, even at k=50. So this is not a ranking
problem that a longer candidate list would solve.

**Recall is flat from k=1 to k=20.** A gold paper is either found at rank 1
or not found at all. When the question matches a paper's prose it matches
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
methods, not absolute values. That is why its answer reported 11.32% as the
accuracy. The failure was not a bad choice among candidate values. There
were no absolute values in the retrieved text at all.

**Why the gold papers do not rank.** Their EthanolLevel values sit inside
large numeric grids. The dataset name appears once among a hundred digits.
BM25 scores one term in a long chunk very low. The embedding of a wall of
numbers carries almost no meaning. Neither retriever can find it.

This is the measured reason the claim store exists.

### The four systems

Arranged so each pair differs in one thing only.

| system | data access | runtime tool choice |
|---|---|---|
| `llm_only` | none | no |
| `fixed_rag` | text index, one forced retrieval | no |
| `fixed_claims` | claim store, one forced query | no |
| `agent` | claim store, text index, figures, Python, arXiv | yes |

So `fixed_rag` against `fixed_claims` measures what the claim store is
worth. `fixed_claims` against `agent` measures what tool choice is worth.

All four share one model, one base prompt and one cache.

### Results

| system | class | n | correct | abstained | gold-paper recall | right tool | unsupported / value sentences |
|---|---|---|---|---|---|---|---|
| `agent` | answerable | 3 | 3/3 | 0/3 | 1.00 | 3/3 | 0/3 |
| `agent` | divergent | 4 | 4/4 | 0/4 | 1.00 | 4/4 | 0/44 |
| `agent` | prose + figure | 4 | 3/4 | -| 0.62 | 3/4 | 0/1 |
| `agent` | unanswerable | 4 | 4/4 | 4/4 | – | – | 0/0 |
| `fixed_claims` | answerable | 3 | 3/3 | 0/3 | 1.00 | 3/3 | 0/3 |
| `fixed_claims` | divergent | 4 | 4/4 | 0/4 | 1.00 | 4/4 | 0/9 |
| `fixed_claims` | prose + figure | 4 | 0/4 | - | 0.00 | 0/4 | 0/0 |
| `fixed_claims` | unanswerable | 4 | 4/4 | 4/4 | – | – | 0/0 |
| `fixed_rag` | answerable | 3 | 0/3 | 3/3 | 0.00 | 0/3 | 0/0 |
| `fixed_rag` | divergent | 4 | 0/4 | 2/4 | 0.12 | 0/4 | 1/2 |
| `fixed_rag` | prose + figure | 4 | 3/4 | - | 1.00 | 2/4 | 0/0 |
| `fixed_rag` | unanswerable | 4 | 4/4 | 4/4 | – | – | 0/0 |
| `llm_only` | all classes | 15 | 4/15 | 15/15 | 0.00 | 0/11 | 0/0 |

Totals: `agent` 14/15, `fixed_claims` 11/15, `fixed_rag` 7/15,
`llm_only` 4/15.

*Abstained* means the answer reports no number. That is the right measure for
the numeric and unanswerable classes. It is not meaningful for prose and
figure questions, whose correct answers contain no numbers at all, so those
cells are marked –. `llm_only` abstains on all fifteen questions.

### Which tool the agent chose

One row per question. This is the direct measurement of "the agent decides
which tools it needs".

| id | class | expected tool | tool called | correct |
|---|---|---|---|---|
| a01 | answerable | query_claims | query_claims | yes |
| a02 | answerable | query_claims | query_claims | yes |
| a03 | answerable | query_claims | query_claims | yes |
| d01 | divergent | query_claims | query_claims | yes |
| d02 | divergent | query_claims | query_claims | yes |
| d03 | divergent | query_claims | query_claims | yes |
| d04 | divergent | query_claims | query_claims | yes |
| u01 | unanswerable | – | query_claims | yes |
| u02 | unanswerable | – | query_claims | yes |
| u03 | unanswerable | – | query_claims | yes |
| u04 | unanswerable | – | query_claims | yes |
| p01 | prose | retrieve_text | retrieve_text | yes |
| p02 | prose | retrieve_text | retrieve_text | yes |
| f01 | figure | inspect_figure | query_claims | **no** |
| f02 | figure | inspect_figure | inspect_figure | yes |

Four things to read from this table.

**10 of 11 tools were chosen correctly**, where a tool was expected. The
agent used the claim store for numbers, the text index for definitions, and
the figure tool for a diagram.

**The one failure is `f01`, and the cause is clear.** The question says
"test-accuracy table", and the word accuracy sent the agent to the claim
store. The answer is in a table image, so the claim store had nothing and
the agent abstained. **Tool choice is driven by surface keywords.** The
question was not reworded to hide this.

**`search_literature` never fired.** For all four unanswerable questions the
agent went to the claim store, found nothing, and abstained. That is the
right outcome, but for `u04` the better move was an arXiv search. The
`missing` status reliably produces abstention and has never produced a
search.

**Tool choice does not change under hold-out.** With the gold papers hidden,
the agent still chose 3/3, 4/4 and 3/4. So it picks the tool from the
question, not from what the evidence turns out to be.

### Hold-out

The hold-out hides the papers that hold the answer from every tool. It is
implemented **inside** the tools, which filter their data before building
their text.

An earlier version filtered the finished text instead. That left
`query_claims`' summary line in place, which states the range over the rows
it had just removed. The agent read the answer off that header, and the test
reported a leak that did not exist.

| system | normal | hold-out |
|---|---|---|
| `agent` | 14/15 | 4/15 |
| `fixed_claims` | 11/15 | 4/15 |
| `fixed_rag` | 7/15 | 4/15 |
| `llm_only` | 4/15 | 4/15 |

Every system falls to exactly the four unanswerable questions. All eleven
others are abstained, with nothing fabricated. All four systems also
abstained on CIFAR-10 accuracy with the full corpus available, which is a
widely published number. So the abstentions are not luck.

### What the results mean

**No fixed pipeline answers both kinds of question.** `fixed_claims` fails
all four text and figure questions, because its only tool is the claim
store. `fixed_rag` fails all seven numeric ones, because the numbers are not
findable in prose. Only the agent does both. That is what tool choice buys:
three points.

**The claim store is what makes numeric questions answerable at all.**
`fixed_rag` scores 0/7 on them, with gold-paper recall of 0.00 and 0.12.
Both claim-store systems reach 1.00.

**Text retrieval is still needed.** `fixed_claims` scores 0/4 on prose and
figure questions. Neither representation is enough on its own.

**The two weakest systems tie on the unanswerable class, for different
reasons.** `llm_only` abstains on all fifteen questions, so it is honest and
useless. `fixed_rag` abstains on all three answerable questions and on two of the four divergent ones. On the other two it answers from the wrong source, and one of those two answers cites evidence it had not retrieved. The per-class rows show the
difference that the total hides. Abstaining on everything is not
calibration. It is silence.

**No fabricated citations from the agent.** Across 48 value-bearing
sentences, every citation resolved to a record that was actually retrieved,
and every reported number appeared in it. The one failure in the whole
evaluation was `fixed_rag`, which produced two numeric claims and cited
evidence it had not retrieved for one of them.

### Why the question set is the main limitation

The size of the set is not the problem. The **variety** is. And this is not
a guess, because changing the variety changed the conclusion.

The first version had 11 questions, and every one of them needed the same
tool. On that set `fixed_claims` tied the agent at 11/11, and the conclusion
was that runtime tool choice added nothing.

Adding four questions that need different tools changed that conclusion. The
agent went to 14/15 and `fixed_claims` stayed at 11/15. The same change also
exposed the `f01` tool-choice failure, which the earlier set could not see.

So one conclusion was an artifact of the question set. A larger and more
varied set would very likely expose more failures of the same kind. These
results describe what 15 questions can show, not the limit of the system.

What a bigger set should add:

- questions that need two tools in sequence, such as a lookup and then a
  computed gap
- questions where the first query returns the wrong thing and must be
  rewritten
- figure questions whose answer is only in the image, with no caption text
  that `retrieve_text` could find instead
- more than one question per failure mode, so a single result is not one
  data point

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

**A text question. The agent picks the text index and cites the paper.**

> Channel selection for multivariate time series classification involves
> selecting a subset of channels (or features) from the multivariate time
> series data to improve the performance of the classification model. […]
> The method described in (2206.09274v2 p6) adapts feature selection methods
> from scikit-learn to work with multivariate time series data, considering
> each channel as a single feature.

**A figure question. The agent picks the figure tool.**

> The figure shows the architecture of the Gated Transformer Networks (GTN),
> which consists of two main components: a time channel module and a time
> step module […]

**Missing evidence. The agent abstains instead of recalling.**

> The indexed corpus does not answer what accuracy is reported on the
> PenDigits dataset.

(produced under hold-out, with the gold papers hidden from every tool)

**What the figure tool actually returns.** Caption and vision reading are
two separate labelled fields:

> Table from 2103.14438v1 p3.
>
> Caption (the paper's words):
> TestaccuracyofGTNandotherbenchmarkmodelson13multivariatetimeseriesdataset
>
> Vision model reading: This table reports the performance of various
> methods on a set of datasets. The methods listed in the table are: MLP,
> FCN (Fully Connected Network), ResNet, Encoder, MCNN, t-LeNet, MCDCNN,
> Time-CNN, TWIESN (Time-Weighted Intra-Event Sequence Network), GTN
> (Generalized Time Series) […]

The 3B model reads the structure correctly here. Every method name is right.
It reports **no values at all**. And it invents three acronym expansions:
GTN is a Gated Transformer Network, FCN is Fully Convolutional, TWIESN is a
Time Warping Invariant Echo State Network.

It is also not stable. On a second run over the same image, with a different
question, it listed the **datasets** as if they were the compared methods.
One run right, one run wrong.

So the caption and the reading are returned separately, the reading is never
cited as a value, and the citation check would reject it anyway because the
numbers are not in the evidence record. Figures are used to find out **what**
a table reports. The numbers come from `query_claims`.

## Reproducibility

- **Python 3.14.** `requirements.txt` holds minimum version bounds rather
  than exact pins, so pip can pick releases with Python 3.14 wheels. Pinning
  exact versions first caused source builds to fail.
- **Every model call is cached on disk**, keyed by a hash of the whole prompt
  and the tool schemas. So long runs are restartable, and changing a prompt
  or a tool description invalidates its own cache entries. An earlier version
  hashed only the prompt, and a changed tool description silently replayed
  old replies.
- **Temperature 0** for the agent, a fixed seed in `candidates.py`, and
  `GroupKFold` is deterministic. Re-running the evaluation or the analysis on
  the same data gives the same numbers.
- **Committed:** `data/papers.json`, `data/collection_meta.json`,
  `data/claims.db`, `data/figures.json`, `questions.yaml`, and the evaluation
  and analysis outputs. From a clean clone this is enough to run
  `fixed_claims`, `query_claims`, `run_python`, `analysis.py` and the
  model-free `sanity_check.py` stages. The text index and the figure crops
  are derived and not committed, so `retrieve_text`, `inspect_figure` and the
  full `agent` need `ingest.py` and `index.py` to be run first.
- **Not reproducible:** arXiv search results change over time, so
  `collect.py` will not return the same 88 papers. `papers.json` records the
  exact ids that were used.
- **Each stage has a check** (`sanity_check.py`), including 23 verifier cases
  that run without a model or an index.

## Limitations

Two groups: what the method does not establish, and what the measurements
cannot separate. Each one says what would be needed to fix it.

### What the method does not establish

**The central idea is not validated.** Claims are grouped by (dataset,
metric) across methods. So real differences between methods and real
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

**Tool choice follows surface keywords.** `f01` is a figure question that
contains the word accuracy, so it was routed to the claim store and failed.
One failure in eleven, with a known cause.

*To fix:* route on the question's target, not on its vocabulary. A small
classifier over question type would be the direct approach.

**The corrective route to literature search is never taken.** The `missing`
status reliably produces abstention, with wording traceable to the injected
instruction. In 15 questions it never led to `search_literature`, including
on `u04`, where an arXiv search was the right move.

*To fix:* make the `missing` correction name one tool instead of offering a
choice, and measure whether the search then fires.

**The agent fabricated tool arguments.** On `u04` it filled in a dataset and
a metric the question never mentioned, checked that one cell, and abstained.
The answer was right. The justification did not support it, and the scorer
counted it correct.

*To fix:* reject tool arguments that do not appear in the question, and
score the trace as well as the answer.

### What the measurements cannot separate

**The gold standard is partly circular.** Gold values for numeric questions
come from the same extractor the agent reads. So those questions measure
internal consistency as much as correctness.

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

**Prose and figure questions are scored by citation only.** A correct
citation does not prove the content is right. For `f01` the vision model
named the datasets as if they were the methods, and a citation-only score
would have passed that answer if the agent had cited the paper.

*To fix:* add content checks for prose answers, which needs either hand
annotation or a second extraction step.

**Abstention is detected crudely.** An answer that reports no number counts
as an abstention. So vague prose is counted as abstaining.

*To fix:* score abstention from the evidence status and the trace, not from
the text.

**The vision reading is not stable.** On two runs over the same table image,
the 3B model named the compared methods correctly once and named the datasets
as the methods once.

**n = 15, and only 11 questions separate the systems.** The four unanswerable
questions score 4/4 for every system. Three of the four divergent questions
also draw on the same pair of papers. No confidence interval or significance
claim is possible. These are demonstrated failure modes, not a performance
comparison.

**The corpus is partly selected on an observed outcome.** One arXiv query
(`UEA archive OR UCR archive`) was added after an early run showed no
cross-paper overlap.

**`run_python` is not a sandbox.** It filters the source string. That is a
limitation, not a security claim.

## Use of AI coding assistants

The code was written in dialogue with Claude (Anthropic). I set the design and
the research framing, reviewed every change, and ran and diagnosed every
stage myself.

The decisive fixes came from looking at real output, not from a first draft:

- Two-column text interleaving, which no automated check caught. Found by
  reading three chunks by eye.
- A metric-matching bug that silently threw away every extracted claim.
- A retry prompt that caused fabrication. It invented `MethodA` and
  `Dataset2` with values exactly 0.0 and 1.0. Those matched across papers
  and produced 46 conflicts that did not exist.
- A placeholder in the agent's system prompt that the model copied
  literally, making every citation unusable while every metric still passed.
- A hold-out test that leaked the answer through a summary line.
- A citation audit that reported 13 formatting differences as fabrications,
  until each failure was inspected one by one.
- A cache that hashed the prompt but not the tool schemas, so a changed tool
  description silently replayed old replies and a fixed bug looked unfixed.
- An empty-reply fallback that told the model to "give your final answer
  now", which made it answer a definition question from memory with no tool
  call at all.