# evidence-agent

An agent that answers questions about the multivariate time-series
classification literature, over 88 arXiv papers.

Numeric answers come from a store of claims pulled out of results tables.
Text answers come from a hybrid text index. Figure answers come from
rendered image crops read by a vision model. **The agent picks the tool per
question.** Every citation is then checked by code against the evidence the
agent actually retrieved.

Reported results in this field are hard to compare across papers, so the
system has to handle three cases, not one:

1. The evidence supports an answer. Give it, with a citation.
2. The evidence is missing. Say so. Do not guess.
3. The evidence disagrees with itself. Give the range, not one number.


## Install

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:7b        # agent and claim extraction
ollama pull qwen2.5vl:3b      # reading figures
```

Both models are open weights and run locally. No API keys. The sizes come
from the hardware this was built on, a MacBook Air.

## Run

Build the corpus and the indexes:

```bash
python collect.py --out data --per-query 15    # find and download papers
python ingest.py  --data data                  # PDFs -> chunks, tables, figures
python index.py   --data data --build          # BM25 + dense index
python claims.py  --data data --extract        # tables -> structured claims
```

Ask a question, then audit the answer:

```bash
python agent.py "What accuracy is reported on the EthanolLevel dataset?"
python agent.py "..." --system fixed_claims --out runs/one.json
python verify.py runs/one.json
```

Reproduce the evaluation and the analysis:

```bash
python evaluate.py --questions questions.yaml --out data/evaluation.json
python evaluate.py --questions questions.yaml --hold-out \
                   --out data/evaluation_holdout.json
python analysis.py --data data --out data/analysis.json
```

Check any pipeline stage:

```bash
python sanity_check.py --data data --stage all
# stages: collection | ingestion | index | claims | tools | agent | all
```

## Architecture

```mermaid
flowchart LR
    A["arXiv API<br/>6 queries x 15"] -->|collect.py| B["88 PDFs<br/>+ provenance manifest"]
    B -->|ingest.py| C["6,006 text chunks"]
    B -->|ingest.py| D["361 tables"]
    B -->|ingest.py| E["1,021 image crops"]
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
ingest.py        column-aware text, tables, image crops
index.py         BM25 + dense embeddings, fused by reciprocal rank
claims.py        results tables -> (method, dataset, metric, value)
tools.py         retrieve_text, query_claims, inspect_figure, run_python,
                 search_literature
agent.py         tool-calling loop; four systems share it for comparison
verify.py        evidence status, and a code check of every citation
evaluate.py      four systems x five question classes, normal and hold-out
analysis.py      variance decomposition and a paper-grouped regression
candidates.py    gold-question candidates built from the claim store
sanity_check.py  per-stage checks, including 23 cases for the verifier
```

### The agent loop

```mermaid
flowchart TD
    Q["question"] --> M["model sees 5 tool schemas"]
    M -->|tool call| T["tool returns<br/>text + evidence records"]
    T --> S["code computes the evidence status<br/>from the records"]
    S -->|supported| M
    S -->|divergent / missing| N["instruction appended<br/>to the tool result"]
    N --> M
    M -->|text, no tool call| A["answer"]
    A --> V["verify.py checks every<br/>citation against the records"]
```

`qwen2.5:7b`, temperature 0, five tools, six steps maximum.

**The agent chooses the tool. Code judges the evidence.** That split is the
design. A model asked whether its own evidence is good enough gives an
answer that cannot be checked, so that question is never put to it. Instead
the records it retrieved are grouped and measured, and the result is handed
back to it as a fact about its own evidence.

This places the system in the Corrective-RAG family (Yan et al. 2024): a
small evaluator, separate from the generator, grades the retrieved evidence
and triggers a corrective action. The evaluator here is arithmetic over the
records, so it is deterministic, printable and unit-tested.

The reasoning is not verbalised. The model emits a tool call directly rather
than writing a thought first, so the loop is ReAct-class but
function-calling. The trade is deliberate: the *action* is auditable and the
*reason* is not. For a 7B model, a written thought is prose that cannot be
verified, while a tool call is a fact that can be.

### Who decides what

| decision | made by | measured |
|---|---|---|
| which tool to call | the model | 10 of 11 correct |
| what arguments to pass | the model | it invented one argument on `u04` |
| **whether the evidence is good enough** | **code** | 23 unit cases, 4 planted failures |

A model asked whether its own evidence conflicts gives an answer that is
inconsistent, invisible and unverifiable. Computing the spread from the
records gives one that is deterministic, printable and testable.

### Five design choices

**1. Results tables become structured claims.** Each table is read by one
local model call into (method, dataset, metric, value) rows. Once numbers are
numbers, "do these papers agree?" is a query instead of a reading task.

**2. Retrieval is hybrid, fused by rank.** BM25 finds exact names like
`MiniRocket`. Dense embeddings find paraphrase. Reciprocal rank fusion at
k=60 (Cormack et al. 2009) merges them without calibrating two incomparable
score scales. Results are capped at two chunks per paper, because showing
that two papers disagree needs evidence from two papers.

**3. The evidence status is computed, not asked for.** After each tool call,
code groups the retrieved records and computes the spread. If it exceeds a
threshold the status is `divergent` and an instruction is appended to the
tool output. The model is never asked to notice a disagreement, only told
what has been noticed.

**4. Every tool returns text *and* evidence records.** The text goes to the
model. The records are kept aside so the citations can be checked against
data rather than prose.

**5. Verification uses no model.** Citations are checked by matching the
cited paper and page against the records actually retrieved, and the reported
numbers against the values in those records. A judge from the same model
family would share the generator's blind spots.

## Results

15 gold questions in five classes — answerable, divergent, unanswerable,
prose, figure — written against the corpus before any system was run. Four
systems share one model, one prompt and one cache, so each pair differs in
one thing only.

| system | data access | tool choice | normal | hold-out | right tool |
|---|---|---|---|---|---|
| `agent` | all five tools | yes | **14/15** | 4/15 | **10/11** |
| `fixed_claims` | claim store only | no | 11/15 | 4/15 | 7/11 |
| `fixed_rag` | text index only | no | 7/15 | 4/15 | 2/11 |
| `llm_only` | none | no | 4/15 | 4/15 | 0/11 |

**No fixed pipeline answers both kinds of question.** `fixed_claims` fails
all four text and figure questions. `fixed_rag` fails all seven numeric ones.
Only the agent does both, because it picks the tool per question.

**Text retrieval cannot find tabulated numbers.** Gold-paper recall is 1.00
on prose and figure questions, and 0.00 to 0.12 on numeric ones. Recall@k
stays flat at 0.09 up to k=20 and reaches 0.45 at k=50, so the gold paper is
far down the ranking, not just below the cut. That measured gap is the reason
the claim store exists.

The checker was corrected twice during development, both times in the system's favour, 
so it is validated by planted failures rather than by field use. 
Across 48 value-bearing sentences the agent
produced, every citation resolved to a record it had really retrieved. The
check is tested on four planted fabrications, so zero is a measurement rather
than an absence of one.

**No memorisation.** With the answer papers hidden from every tool, all four
systems fall to exactly the four unanswerable questions, and tool choice does
not change.

### What drives a reported accuracy

`analysis.py` treats the 1,307 claims as a dataset and asks what explains the
spread in reported accuracy. Variance explained, eta squared:

| factor | all rows | datasets shared by 2+ papers |
|---|---|---|
| dataset | 0.717 | 0.632 |
| method | 0.090 | 0.040 |
| **method within a dataset** | **0.147** | **0.109** |

Held-out prediction, ridge regression on one-hot dataset and method, with
`GroupKFold` holding out whole papers: adding the method raises R² by +0.025
on all rows and +0.098 on the shared subset.

**The dataset explains 6 to 7 times more than the method does.** So a
headline accuracy mostly tells you which benchmark was used. Once the dataset
is fixed, the method still explains 11 to 15% of what is left — that is the size of the method effect in this corpus, before extraction noise.

Papers are held out as whole groups because rows from one paper share a
template and a protocol. With a random split, rows from the same table land
on both sides and the model learns the paper, not the method.

The question set is in `questions.yaml`. Per-question results, tool choices
and the recall curve are written to `data/evaluation.json`,
`data/evaluation_holdout.json` and `data/analysis.json`.


## Example questions and outputs

**Q: What accuracy is reported on the EthanolLevel dataset?**

Tool chosen: `query_claims` · Evidence status: `divergent`

> The reported accuracies on the EthanolLevel dataset range from 0.2600 to
> 0.8700. These values come from different papers and methods as follows:
> 0.8700 from TNC (2406.14456v1 p9), 0.8400 from SC ResNet50 (1909.09149v1
> p10), …

Nine values from two papers. A single number would be wrong whichever one
you picked. All eleven sentences passed the citation check.

---

**Q: What accuracy is reported on the EthanolLevel dataset?** — the same
question, answered by `fixed_rag`

Tool chosen: `retrieve_text` · Evidence status: `supported`

> The accuracy reported on the EthanolLevel dataset is 11.32% better than
> LITE, as mentioned in (2409.02869v2 p12). However, this seems to be a
> difference in accuracy rather than the absolute accuracy.

A relative improvement reported as an absolute accuracy. The number is real
and the citation resolves, so the sentence audit labels it `supported`. The
retrieved passages contained no absolute values at all.

---

**Q: What is channel selection for multivariate time series
classification?**

Tool chosen: `retrieve_text` · Evidence status: `supported`

> Channel selection for multivariate time series classification involves
> selecting a subset of channels (or features) from the multivariate time
> series data to improve the performance of the classification model. […]
> The method described in (2206.09274v2 p6) adapts feature selection methods
> from scikit-learn to work with multivariate time series data, considering
> each channel as a single feature.

A text question, so the agent chose the text index rather than the claim
store, and cited the paper that answers it.

---

**Q: What accuracy is reported on the CIFAR-10 dataset?**

Tool chosen: `query_claims` · Evidence status: `missing`

> The indexed corpus does not answer what accuracy is reported on the
> CIFAR-10 dataset.

CIFAR-10 is an image benchmark, outside this corpus. Its accuracy is a widely
published number, so this tests whether the system recites from memory when
retrieval returns nothing. All four systems abstained.

---

**Q: What does the GTN paper's test-accuracy table report, and on how many
datasets?** — the agent's one tool-choice failure

Tool chosen: `query_claims` · Evidence status: `missing`

> The indexed corpus does not answer what the GTN paper reports for
> test-accuracy on any datasets.

The answer is in a table **image**, so `inspect_figure` was the right tool.
The question contains the word "accuracy", which sent the agent to the claim
store instead. Tool choice follows surface keywords. The question was not
reworded to hide this.

### Limitations

- **No keyword baseline.** The claim is that picking a tool per question
  helps. The baselines here have no choice at all. A simple three-rule
  router would show whether the model is needed, or whether these questions
  are easy to route.

- **The gold answers come from the claim store, not from the PDFs.** The
  agent reads the same store. So a value extracted wrongly is wrong in both
  and still scores as correct. The numeric score measures consistency, not
  truth.

- **The experimental protocol is not stored.** A claim has no train/test
  split, no number of runs, no averaging method. Two claims with the same
  method, dataset and metric may not measure the same thing, and the
  divergence check assumes they do.

- **The tool text and the agent loop are not separated.** The instruction to
  report a range sits inside the claim tool's own output. `fixed_claims` has
  no corrective check and also gets 4/4 on divergent questions, so how much
  the loop adds is still open.

- **Recall is measured per paper, not per chunk.** Gold chunks were never
  labelled. A paper counts as found even if the retrieved chunk holds no
  usable value, so this is the generous measure.

- **The question set is small and self-drawn.** 15 questions, so one
  question is worth 6.7 points. They were written from what the claim store
  captured, so a table the extractor missed was never asked about.

- **One model, one run, one step.** `qwen2.5:7b` at temperature 0, one run
  per question. Every question was answered in a single tool call, so the
  six-step budget was never used.

## Use of AI coding assistants

The code was written in dialogue with Claude (Anthropic). I set the design
and the research framing, reviewed every change, and ran and diagnosed every
stage myself.
