# evidence-agent

An agent that answers questions about the multivariate time-series
classification literature, over 88 arXiv papers.

Numeric answers come from a store of claims pulled out of results tables.
Text answers come from a hybrid text index. Figure answers come from
rendered image crops read by a vision model. **The agent picks the tool per
question.** Every citation is then checked by code against the evidence the
agent actually retrieved.

Reported results in this field are hard to compare across papers, so a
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
| Architecture and design choices | [below](#architecture), in full in [ARCHITECTURE.md](ARCHITECTURE.md) |
| Example questions and outputs | [below](#example-questions-and-outputs) |
| Evaluation results | [below](#results), in full in [EVALUATION.md](EVALUATION.md) |

## Install

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:7b        # agent and claim extraction
ollama pull qwen2.5vl:3b      # reading figures
```

All models are open weights and run locally. No API keys. The model sizes
come from the hardware this was built on, a MacBook Air: a 7B text model and
a 3B vision model are what fit in memory.

Tested with Python 3.14, torch 2.15 on MPS, sentence-transformers 6.3,
pdfplumber 0.11.11, pypdfium2 5.15, rank-bm25 0.2.2, numpy 2.5,
scikit-learn 1.9.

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
agent.py         tool-calling loop; five systems share it for comparison
verify.py        evidence status, and a code check of every citation
evaluate.py      five systems x five question classes, normal and hold-out
analysis.py      variance decomposition and a paper-grouped regression
candidates.py    gold-question candidates built from the claim store
sanity_check.py  per-stage checks, including 23 cases for the verifier
```

### Five design choices

**1. Results tables become structured claims.** Each table is read by one
local model call into (method, dataset, metric, value) rows. Once numbers
are numbers, "do these papers agree?" is a query instead of a reading task.

**2. Retrieval is hybrid, fused by rank.** BM25 finds exact names like
`MiniRocket`. Dense embeddings find paraphrase. Reciprocal rank fusion at
k=60 (Cormack et al. 2009) merges them without calibrating two incomparable
score scales. Results are capped at two chunks per paper, because showing
that two papers disagree needs evidence from two papers.

**3. The evidence status is computed, not asked for.** After each tool call,
code groups the retrieved records and computes the spread. If it exceeds a
threshold the status is `divergent` and an instruction is appended to the
tool output. The model is never asked to notice a disagreement, only told
what has been noticed. This is the Corrective-RAG pattern: a small evaluator
separate from the generator.

**4. Every tool returns text *and* evidence records.** The text goes to the
model. The records are kept aside so the citations can be checked against
data rather than prose.

**5. Verification uses no model.** Citations are checked by matching the
cited paper and page against the records actually retrieved, and the
reported numbers against the values in those records. A judge from the same
model family would share the generator's blind spots.

Full detail, with the cost of each choice, is in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Results

15 gold questions in five classes, written against the corpus before any
system was run. Five systems, arranged so each pair differs in one thing.

| system | data access | tool choice | normal | hold-out | right tool |
|---|---|---|---|---|---|
| `agent` | all five tools | yes | **14/15** | 4/15 | **10/11** |
| `fixed_claims` | claim store only | no | 11/15 | 4/15 | 7/11 |
| `fixed_rag` | text index only | no | 7/15 | 4/15 | 2/11 |
| `llm_only` | none | no | 4/15 | 4/15 | 0/11 |

**No fixed pipeline answers both kinds of question.** `fixed_claims` fails
all four text and figure questions. `fixed_rag` fails all seven numeric
ones. Only the agent does both, because it picks the tool per question.

**Text retrieval cannot find tabulated numbers.** Gold-paper recall is 1.00
on prose and figure questions, and 0.00 to 0.12 on numeric ones. The values
sit inside results grids, which do not rank as prose. That measured gap is
the reason the claim store exists.

**No fabricated citations.** Across 48 value-bearing sentences the agent
produced, every citation resolved to a record it had really retrieved. The
check is tested on four planted fabrications, so zero is a measurement
rather than an absence of one.

**No memorisation.** With the answer papers hidden from every tool, all
systems fall to exactly the four unanswerable questions.

The question set, the retrieval recall curve, the per-question tool-choice
table, the hold-out, the variance analysis and the limitations are in
[EVALUATION.md](EVALUATION.md).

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

A relative improvement reported as an absolute accuracy. The number is real,
the citation resolves, and the sentence audit labels it `supported`. This is
why sentence-level checking is not enough: the retrieved passages contained
no absolute values at all.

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

CIFAR-10 is an image benchmark, outside this corpus. Its accuracy is a
widely published number, so this tests whether the system recites from
memory when retrieval returns nothing. All five systems abstained.

---

**Q: What does the GTN paper's test-accuracy table report, and on how many
datasets?** — the agent's one tool-choice failure

Tool chosen: `query_claims` · Evidence status: `missing`

> The indexed corpus does not answer what the GTN paper reports for
> test-accuracy on any datasets.

The answer is in a table **image**, so `inspect_figure` was the right tool.
The question contains the word "accuracy", which sent the agent to the claim
store instead. **Tool choice follows surface keywords.** The question was not
reworded to hide this.

## Use of AI coding assistants

The code was written in dialogue with Claude (Anthropic). I set the design
and the research framing, reviewed every change, and ran and diagnosed every
stage myself.

The decisive fixes came from inspecting real output, not from a first draft.
Four examples:

- **Two-column text interleaving**, which every automated check passed.
  Found by reading three chunks by eye.
- **A placeholder in the agent's prompt.** It showed the citation shape as
  `(paper_id pNN)`, and the model copied the words `paper_id` into every
  citation. Every metric still passed while the answers were unusable as
  evidence.
- **A hold-out test that leaked the answer** through a summary line, and so
  reported a memorisation leak that did not exist.
- **A cache that hashed the prompt but not the tool schemas**, so a changed
  tool description replayed old replies and a bug I had just fixed looked
  unfixed.

The full list is at the end of [ARCHITECTURE.md](ARCHITECTURE.md).