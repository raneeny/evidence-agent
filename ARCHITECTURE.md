# Architecture and design choices

Detail behind the summary in [README.md](README.md#architecture). Each part
says what it does, why it is built that way, and what the choice costs.

## Who decides what

Worth stating up front, because it is the question the design turns on.

| decision | made by | how it is measured |
|---|---|---|
| which tool to call | the model | 10 of 11 correct, one failure with a known cause |
| what arguments to pass | the model | it invented one argument on `u04` |
| **whether the evidence is good enough** | **code** | 23 unit cases, 4 of them planted failures |

Tool choice is the model's. Judging the evidence is deliberately not.

A model asked whether its own evidence conflicts gives an answer that is
inconsistent, invisible and unverifiable. Computing the spread from the
records gives one that is deterministic, printable and testable. That is the
Corrective-RAG pattern: a small evaluator, separate from the generator.

**The cost:** the code only detects the conflict that was written down, a
numeric spread over (dataset, metric). It cannot notice that two papers used
different train/test splits, or that a value is on-topic but does not answer
the question. A model might. Nobody coded those.

## Collection — `collect.py`

Six arXiv API queries, 15 hits each, covering multivariate classification,
anomaly detection, benchmarking, interpretability, and the UEA and UCR
archives.

Downloads skip files that already exist, so a rerun is cheap. HTTP errors
retry after 3 and 6 seconds. A 404 does not retry — an earlier version used
`if error.response`, and a `requests.Response` is falsy on an error status,
so every 404 was retried three times.

`papers.json` records the exact arXiv id of every paper and which query
found it. `collection_meta.json` records the queries, the date, and the hit
count per query.

**Why arXiv only.** It is the only source with one open API and free
full-text PDFs, so it is the only one that can be collected automatically.
ACM and IEEE have neither.

**What that costs.** No venue or peer-review signal, so an unreviewed
preprint is weighted like a published paper. And an arXiv version can report
different numbers from the camera-ready version, because tables get rerun
during review. So part of the spread this system reports may be
preprint-versus-published difference. Citations do name the exact version
read, for example `2305.16642v1`, so each claim is traceable to one
document.

**Not reproducible.** arXiv results change over time, so re-running the
search returns a different 88 papers. `papers.json` is the record of what
was used.

## Ingestion — `ingest.py`

`pdfplumber` reads text and tables. `pypdfium2` renders the image crops.

**Why two PDF libraries.** `pdfplumber` exposes per-word coordinates but
cannot render a page. `pypdfium2` renders but is weak on structured text.

**Why not a high-level PDF-to-markdown tool.** Those hide the word
coordinates, and the coordinates are what make the two-column fix possible.

Four things go wrong, each handled explicitly:

**Two-column reading order.** Words are binned by x position and the
emptiest vertical band is taken as the gutter. The test uses the **median**
column occupancy, not the mean: a full-width title crosses the gutter, and
with a mean the title hides the gap. A row crossing the gutter with a gap
under 15pt counts as full-width.

Without this, text from the two columns interleaves. Every automated check
looked healthy. The problem was found by reading three chunks by eye.

**Rotated text** is removed before extraction, or sideways tables come out
reversed.

**Section labels** carry across page boundaries. Resetting per page left 66%
of chunks labelled `unknown`; threading the state gave 3%.

**Lost word spacing.** Some PDFs produce text with no spaces. A tuned
`x_tolerance` took these from 10% to 8%. Captions have the same problem, so
caption matching strips spacing from both sides.

Output: 6,006 chunks of 180 words with 40 overlap, 361 tables, 1,021 crops,
0 papers that failed to parse.

**What this part costs.**

- Reading order is reconstructed, not known. Three chunks were checked by
  eye; the other 6,003 are unverified.
- Chunk size was never tuned. A value and its method label can land in
  different chunks.
- Only tables `pdfplumber` can see. Tables without ruling lines, or split
  across pages, are missed. 64 of 88 papers have at least one table.
- Figure regions are inferred from caption position; nothing checks that a
  crop contains its figure.
- The 8% data loss is not random. It depends on how the PDF was produced,
  not on what it says.

## Retrieval — `index.py`

Two retrievers run separately and are merged by rank.

| | |
|---|---|
| BM25 | `rank_bm25`, rebuilt at load rather than pickled, because a pickled object breaks on a library upgrade |
| dense | `bge-small-en-v1.5`, 384 dimensions, L2-normalised, with the model's query prefix |

**Reciprocal rank fusion, k=60** (Cormack et al. 2009). For each chunk:
`1/(60+rank_bm25) + 1/(60+rank_dense)`.

*Why fusion and not score addition.* BM25 scores are unbounded, cosine
scores lie in [-1, 1]. Adding them means BM25 always wins. Fusion uses only
positions, so no calibration is needed.

*What k does.* At k=0, rank 1 scores 1.000 and rank 2 scores 0.500, so one
list's top hit dominates. At k=60 they are 0.0164 and 0.0161, nearly equal,
so a chunk must do well in **both** lists. k=60 is a published default, not
a value tuned until the numbers improved.

*Why no stemming.* Stemming damages `PenDigits` and `MiniRocket`.

**The per-paper cap.** Search takes the top 50 by fusion and keeps at most
two chunks per paper. Without it, one paper filled three of five slots: its
sections repeat its own vocabulary and rank together. The cap was added for
source diversity and also raises gold-paper recall at k=50 from 0.27 to
0.45, because 50 slots then cover at least 25 papers.

**Three filters** reduce 6,006 chunks to 4,855:

| filter | why |
|---|---|
| reference sections | a method name matches fifty citation strings |
| mean word length over 14 characters | spacing lost, so both retrievers fail |
| fewer than five words | nothing to match |

**What this part costs.**

- Dense search is brute force: one dot product against all 4,855 vectors. No
  FAISS, no HNSW. Fine here, not at a million chunks.
- No cross-encoder reranker. This is the largest missing component.
- No query rewriting. The question goes in verbatim, and a spot check showed
  that `"PenDigits accuracy"` and the full sentence retrieve differently.
- `depth`, `per_paper`, `top_k` and the 14-character filter were hand-picked.
  Only `k=60` has a citation behind it.
- The retrieval evaluation is paper-level, not chunk-level, because gold
  chunks were never labelled. That makes it the generous measure: a paper
  counts as found even if the retrieved chunk contains no number.

## Claim extraction — `claims.py`

```
361 tables -> filter -> 75 sent -> 3,195 raw claims from 20 tables
                                -> 9 checks -> 1,307 kept
```

**Why a general language model and not a table model.** TAPAS and TaBERT
exist. `qwen2.5:7b` was used because it is the same model as the agent, it
needs no extra dependency, and JSON mode makes the output parseable. The
cost is hallucination, which is why nine checks sit behind it.

**Why a model at all, rather than rules.** A grid is ambiguous. Are methods
the rows or the columns? Which metric is this? Is `DTW` a method or a row
label like `Average`? What about `N/A`, `-`, `97.5 ± 0.3`, `**98.4**`?
Across 361 tables from 88 LaTeX templates, rules fail. The model reads the
caption and the header and decides.

**Input and output.** The caption plus the grid as text, capped at 2,500
characters, `num_predict` 2,000. The model returns a compact matrix:

```json
{"metric": "accuracy",
 "datasets": ["PenDigits", "EthanolLevel"],
 "rows": [{"method": "ROCKET", "values": [98.40, 26.00]}]}
```

The first version asked for one record per cell, which repeated the names
every time, used about four times the tokens, and kept truncating the JSON
mid-object.

**Nine checks.** The three that matter:

- **Every name must appear in the source grid**, compared after removing
  non-alphanumerics. This is the anti-fabrication check. It rejected 728 of
  3,195 raw claims, so **23% of raw claims named something that was not in
  their own table**.
- **Table self-consistency.** If one (method, dataset, metric) appears twice
  with different values, the whole table is discarded, because that means
  the grid was misread.
- **Percentage rescaling.** Bounded metrics above 1.0 are divided by 100, so
  `72.4` and `0.724` become the same claim. Without this the same result
  from two papers looks like a disagreement of 71.7.

The other six: ordered substring matching for metric names, dataset and
method alias tables, placeholder detection, aggregate-column rejection,
decoration stripping, and a transposition check.

The metric matching is worth one note. The first version used an exact
dictionary lookup, failed on headers like `Acc (x)`, and silently discarded
every claim in the run.

**Why SQLite.** Grouping by dataset and metric, counting papers per group
and taking a range are SQL. In a JSON file each of those is hand-written
every time. The file is 204 KB and is committed, so the claim path runs from
a clean clone.

**What this part costs.**

- **Coverage.** Of 361 tables, 75 passed the filter and 20 produced claims.
  So 55 tables that looked like results tables produced nothing — a 73%
  failure rate on exactly the tables wanted. The 286 never sent are mostly
  dataset statistics and hyperparameter tables, where rejection is correct.
- **No protocol is captured.** No split, no number of runs, no averaging
  method. So two claims with the same method, dataset and metric may not be
  measuring the same thing. This is the root cause of the construct problem
  in [EVALUATION.md](EVALUATION.md#limitations).
- **The vocabulary is the sampler.** `DATASET_VOCAB` and the alias tables
  decide what survives, so the store samples what the word list recognises.
- **Visible noise.** `SC ResNet50 ResNet152` is three method names merged.
  `TNC[38]` kept its citation marker. The dataset list contains `999`, `128`
  and `aaltd0` to `aaltd7`, which are column headers and fold indices.
- **The 2,500-character cap truncates silently**, with no warning and no
  count. A likely cause of some of the 55 failures.
- **No per-claim confidence.** A claim from a clean ruled table looks
  identical to one from a mangled grid.
- **Precision is spot-checked, not measured.** Several tables were opened and
  compared against their claims and matched. That is not a number with a
  confidence interval.

## Tools — `tools.py`

Five tools. Each returns `{"text": ..., "evidence": [...]}`.

**This split is the design decision that holds the project together.** The
text goes into the conversation. The evidence records never do — they are
kept aside so the citations can be checked against data. Without it there is
nothing to check a citation against.

| tool | returns | how it finds things |
|---|---|---|
| `retrieve_text` | top-k passages with paper, page, section | BM25 + dense + rank fusion |
| `query_claims` | claims by dataset, method or metric, with the range | SQL on normalised names |
| `inspect_figure` | a crop's caption **and** a vision reading, separately | caption word overlap, then a vision model |
| `run_python` | arithmetic over claim rows | a restricted snippet |
| `search_literature` | arXiv papers **not** in the local index | arXiv API, minus the local ids |

`query_claims` normalises before it looks up: `IT` becomes `InceptionTime`,
`ArabicDigits` becomes `SpokenArabicDigits`. It also de-duplicates, because
a paper repeating a table in an appendix would otherwise look like two
pieces of evidence.

`inspect_figure` keeps the caption and the vision reading as two separate
labelled fields. The caption is the paper's words; the reading is
interpretation. They are never merged, so the interpretation cannot become a
cited value. That is enforced by the data shape, not by instruction.

**What this part costs.**

- **`query_claims` carries an instruction in its own output.** When values
  span more than 0.02 across papers, the header says: report the range and
  attribute each value. That moves behaviour to where the data is, and it
  also confounds the result — `fixed_claims` has no corrective check and
  still scores 4/4 on divergent questions, so the instruction is doing most
  of the work.
- **Tool descriptions drive tool choice more than the prompt does.**
  Rewriting `retrieve_text`'s description changed the agent's behaviour on
  prose questions. How much of "the agent decides" is really "the
  description decides" is unmeasured.
- **`query_claims` is brittle to its argument.** It needs an exact
  normalised name, with no fuzzy fallback.
- **`run_python` is not a sandbox.** It blocks `import`, `open`, `eval`,
  `exec`, `__`, `getattr` and `subprocess` by reading the source string. A
  filter, not isolation. It was also never called in the evaluation.
- **The vision reading is unstable.** Same table image, two runs: once it
  named the compared methods correctly, once it listed the datasets as the
  methods.
- **`find_figures` has no semantics.** It counts shared words between query
  and caption, so a figure whose caption uses different words is unfindable.
- **`EXCLUDE` is a module global**, so two evaluations with different
  exclusions cannot run at once.

## The agent — `agent.py`

```
question
  -> model sees 5 tool schemas
  -> model emits a tool call
  -> tool returns {text, evidence}
  -> evidence_status computed FROM THE RECORDS
  -> if missing or divergent: an instruction is appended to the tool result
  -> back to the model
  -> when the model emits text and no tool call: that is the answer
  -> verify.py checks every citation against the records
```

`qwen2.5:7b`, temperature 0, five tool schemas, six steps maximum.

**Agent type.** The model writes no thought; it emits a tool call directly.
So this is ReAct-class but **not ReAct** — function calling skips the
explicit reasoning step. With the evidence check in the loop it belongs to
the **Corrective-RAG** family (Yan et al., 2024): a lightweight evaluator
grades the evidence and triggers a corrective action.

**Why not the alternatives.**

| | needs | why not here |
|---|---|---|
| ReAct, verbalised | reliable written reasoning | a 7B model's written thought is not checkable, and this model was already returning empty replies |
| Reflexion | a signal that the last attempt was bad | there is none; nothing tells the agent its answer was wrong |
| Self-RAG | trained reflection tokens | needs fine-tuning data |
| tree search, plan-and-execute | branches, or an upfront plan | these questions need one tool call, and branching multiplies model calls |

**The corrective step is appended to the last tool result**, not sent as a
new user turn. An earlier version did the latter, which broke the
`assistant -> tool -> assistant` order the chat template expects, and the
model replied with no tool call and no text at all. Each status is injected
at most once, so a stubbornly divergent question cannot consume the budget.

**If the budget runs out**, the model is asked once more with tools switched
off and told to use only what the tools returned. An earlier fallback just
said "give your final answer now", and the model answered a definition
question from its own memory with no tool call.

**An empty answer is recorded as empty**, not scored as an attempt.
Producing no answer is a different failure from producing a wrong one.

**Two prompt findings, both from measurement.** The prompt showed the
citation shape as `(paper_id pNN)`, and the model copied the words
`paper_id` into every citation while every metric still passed. And the
prompt had to state which tool is for what, and that at least one tool must
be called — without that the model answered text questions from memory.

**Why no agent framework.** The loop is about 60 lines and the schemas are
plain dicts. Three things had to be controlled that a framework hides: the
`{text, evidence}` split, the exact position of the injected correction, and
the cache key. All three produced findings. The cost is no streaming, no
graph-level retries, no parallel tool calls — acceptable for a prototype
where the loop is the measurement, not for production.

**What this part costs.**

- **No reasoning trace.** Function calling gives an auditable *action* but no
  visible *reason*. Which tool was called is recordable; why is not.
- **It never chained two tools.** Every question used exactly one call, so
  the multi-step capability is unexercised.
- **`search_literature` never fired**, including on the one question where
  an arXiv search was the right move.
- **The answer has no uncertainty attached.** A three-valued status is
  coarse; there is no probability and no calibration.

## Verification — `verify.py`

The model **writes** its citations. A written citation is a string: it looks
identical whether the page was retrieved or invented. So "the agent cites
its sources" is not a property until something checks it.

`verify.py` does two jobs over the same input, the evidence records.

| job | when | called by |
|---|---|---|
| grade the evidence, drive the loop | during the run | `agent.py` |
| audit a finished answer's citations | after the answer exists | `evaluate.py`, and its own CLI |

**The audit, step by step.** Split the answer by line first, so a bulleted
list of 16 values is 16 claims. Pull out the citations. Remove the citations
**and any bare paper id** before reading numbers, because otherwise `p26`
and the digits inside `2611.31525` are read as reported values. Pull out the
numbers — decimals and integer percentages only, so "16 values" and "step 3"
are not treated as claims. Then compare, with ±0.005 tolerance and the
percent/fraction variants, so `98.71` matches `0.9871`.

| label | meaning |
|---|---|
| `supported` | cites evidence, nothing failed |
| `unsupported` | a citation is unreadable or absent, or a value is not in the evidence |
| `unattributed` | the value is in the evidence, but the sentence cites nothing |
| `no claim` | prose with no number and no citation |

**No model is involved**, and no network. The whole file is Python standard
library: `re`, `collections`, `json`, `argparse`.

**It has positive controls.** `sanity_check.py --stage agent` runs 23 cases
with no model and no index. Four plant a failure and require it to be
caught: a fabricated citation, the right paper with the wrong page, a
fabricated value, and an unreadable citation shape. So zero unsupported
sentences is a measurement rather than an absence of one.

**What this part costs.**

- **It checks traceability, not correctness.** The `fixed_rag` answer above
  passes every check and is still a category error. The audit answers "is
  this number in the evidence", not "does this answer the question".
- **It cannot check prose.** A sentence with a citation and no number is
  `supported` automatically.
- **It was corrected twice, and both times the score improved.** Version 1
  flagged 13 sentences, all real citations written without parentheses.
  Version 2 flagged 1, a working citation beside a bare paper name. Version 3
  flags 0. Both were rules rather than exceptions, but both moved the number
  in the system's favour.
- **The citation regex is an accept-list.** A format not seen before is
  either flagged wrongly or slips through.
- **Bare integers are never checked**, so a fabricated count goes undetected.
- **The status is vacuous over text evidence**, because text records have no
  value field to group.
- **It has never caught a real fabrication** in 15 questions. Either there
  were none, or the check is too weak at this scale to find one.

## Reproducibility

- **Python 3.14.** `requirements.txt` holds minimum version bounds rather
  than exact pins, so pip can pick releases with Python 3.14 wheels. Pinning
  exact versions first caused source builds to fail.
- **Every model call is cached on disk**, keyed by a hash of the whole prompt
  **and the tool schemas**. Long runs are restartable, and changing a prompt
  or a tool description invalidates its own entries. An earlier version
  hashed only the prompt, so a changed tool description silently replayed old
  replies.
- **Temperature 0**, a fixed seed in `candidates.py`, and `GroupKFold` is
  deterministic. Re-running on the same data gives the same numbers.
- **Committed:** `papers.json`, `collection_meta.json`, `claims.db`,
  `figures.json`, `questions.yaml`, and the evaluation and analysis outputs.
  That is enough from a clean clone to run `fixed_claims`, `query_claims`,
  `run_python`, `analysis.py` and the model-free `sanity_check.py` stages.
  The text index and the image crops are derived and not committed, so
  `retrieve_text`, `inspect_figure` and the full `agent` need `ingest.py` and
  `index.py` first.
- **Not reproducible:** arXiv search results change, so `collect.py` will not
  return the same 88 papers. `papers.json` is the record of what was used.

## Full list of bugs found by inspecting output

Each of these passed every automated check that existed at the time.

1. **Two-column text interleaving.** Found by reading three chunks by eye.
   The first two fixes failed: a mean-based emptiness test was masked by a
   full-width title, and a word-straddle test split the title.
2. **66% of chunks labelled `unknown`**, because the section label reset on
   every page.
3. **A merged-heading fix that silently deleted text**, because a greedy
   regex swallowed the sentence sharing the line with the heading.
4. **`extract_tables` running on the unfiltered page**, so rotated tables
   still produced reversed grids.
5. **An exact dictionary lookup for metric names**, which failed on `Acc (x)`
   and silently discarded every claim in the run.
6. **JSON truncating mid-object**, because the output format repeated the
   method, dataset and metric for every cell.
7. **A retry prompt that caused fabrication.** Telling the model to assume
   accuracy when no metric was named removed its way to decline. It invented
   `MethodA` and `Dataset2` with values exactly 0.0 and 1.0, which then
   matched across papers and manufactured 46 conflicts that did not exist.
8. **The embedding model rebuilt on every call** inside `dense_ranking`.
9. **Three of five retrieval hits from one paper**, fixed by the per-paper
   cap.
10. **A placeholder in the agent's prompt.** `(paper_id pNN)` was copied
    literally into every citation.
11. **A corrective step sent as a user turn**, which broke the chat template
    and made the model return nothing at all.
12. **A hold-out test that leaked the answer** through `query_claims`'
    summary line, which states the range over the rows it had just removed.
13. **A citation audit that reported 13 formatting differences as
    fabrications**, until each failure was inspected one by one.
14. **A cache that hashed the prompt but not the tool schemas**, so a changed
    tool description replayed old replies and a fixed bug looked unfixed.
15. **An empty-reply fallback that said "give your final answer now"**, which
    made the model answer a definition question from memory with no tool call.
