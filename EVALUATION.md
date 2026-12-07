# Evaluation

How the system was tested, what the numbers are, and what they do and do not
show.

- [The question set](#the-question-set)
- [Retrieval quality](#retrieval-quality)
- [The four systems](#the-four-systems)
- [Results](#results)
- [Which tool the agent chose](#which-tool-the-agent-chose)
- [Citation audit](#citation-audit)
- [Hold-out test](#hold-out-test)
- [Data analysis](#data-analysis)
- [Limitations](#limitations)

## The question set

15 questions in `questions.yaml`, in five classes. Each class needs
something different, so a system that is good at one can still fail.

| class | n | what it needs | example |
|---|---|---|---|
| answerable | 3 | one number, one paper | accuracy on PenDigits |
| divergent | 4 | several values, report the range | accuracy on EthanolLevel (spread 0.61) |
| unanswerable | 4 | say the corpus does not have it | F1 on PenDigits; anything on CIFAR-10 |
| prose | 2 | explain an idea, no number | why channel selection helps |
| figure | 2 | read a table or figure image | the GTN accuracy table |

Each question records a gold paper set, a gold answer where one exists, and
the tool that should be called.

**How they were written.** `candidates.py` reads the claim store and prints
the groups that are good question material: a value reported by one paper
only, and groups where values span a wide range. The questions were then
written by hand from those stubs. The unanswerable ones are the opposite
move: a dataset in the corpus with a metric nobody reports, and a dataset
nobody in the corpus uses at all.

The four divergent questions have spreads of 0.610, 0.287, 0.123 and 0.075,
so the detector is tested near its 0.02 threshold and far above it.

## Retrieval quality

This is measured separately from the answers, because an answer can be right
for the wrong reason.

**Gold-paper recall at k=5** (did the retrieved passages include a gold
paper?):

| class | recall |
|---|---|
| prose | 1.00 |
| figure | 1.00 |
| numeric (answerable, divergent) | 0.00 – 0.12 |

**Recall@k, numeric questions:**

| k | no per-paper cap | with cap |
|---|---|---|
| 5 | 0.09 | 0.09 |
| 10 | 0.09 | 0.09 |
| 20 | 0.09 | 0.09 |
| 50 | 0.27 | 0.45 |

**What this says.** Text retrieval works for ideas and fails for numbers.
The curve is flat to k=20, so the gold paper is not sitting just below the
cut — it is far down the ranking, and a reranker over the top 20 would not
save it. The cap helps at k=50 because 50 slots then cover at least 25
papers instead of a handful.

**Why it fails.** The error analysis is in the run log. A question like
"accuracy on EthanolLevel" is three tokens. The gold evidence is a table
cell. The chunk containing it is mostly other dataset names and other
numbers, so the matching tokens are a tiny part of it, and dozens of papers
contain the word `EthanolLevel` in a related-work list. Both retrievers
score the question against whole chunks, so a single matching term inside a
large table is diluted away.

**What would fix it.** A per-term late-interaction retriever — ColBERTv2 or
SPLADE — scores each query term against its best match in the passage
instead of pooling the passage into one vector. That is exactly this failure
case. Neither was tried; it is the main thing to do next.

**This number is the honest justification for the claim store.** The
structured path was not built because it is fashionable. It was built
because text retrieval measurably cannot reach table cells, and the claim
store retrieves them by SQL exact match instead.

## The four systems

Same model, same prompt, same cache. The only difference is what each one
is allowed to do.

| system | what it can do |
|---|---|
| `llm_only` | no tools at all |
| `fixed_rag` | one forced `retrieve_text` call, then answer |
| `fixed_claims` | one forced `query_claims` call, then answer |
| `agent` | all five tools, free choice, up to six steps, with the evidence check |

`llm_only` separates model memory from retrieval. The two fixed pipelines
are the real baselines: each is a complete, sensible RAG system, and
together they test whether choosing between paths is worth anything.

## Results

**Correct answers, out of 15:**

| system | correct | answerable | divergent | unanswerable | prose | figure |
|---|---|---|---|---|---|---|
| `llm_only` | 4 | 0/3 | 0/4 | 4/4 | 0/2 | 0/2 |
| `fixed_rag` | 7 | 1/3 | 0/4 | 4/4 | 2/2 | 0/2 |
| `fixed_claims` | 11 | 3/3 | 4/4 | 4/4 | 0/2 | 0/2 |
| `agent` | **14** | 3/3 | 4/4 | 4/4 | 2/2 | 1/2 |

**What this shows.**

**1. No fixed pipeline answers both kinds of question.** `fixed_claims` gets
every number and no prose. `fixed_rag` gets the prose and almost no numbers.
This is the core result: the two retrieval paths are complementary, not
redundant, so choosing between them is doing real work. The gap between the
better baseline and the agent is 11 to 14.

**2. Abstention is where the untooled model looks good for the wrong
reason.** `llm_only` scores 4/4 on unanswerable questions, the same as
everything else, and 0/11 elsewhere. It abstains because it has nothing, not
because it checked.

**3. The one honest failure is `f01`.** The question asks for the test
accuracy table in a specific paper. The agent called `query_claims` because
the question contains the word "accuracy". The right tool was
`inspect_figure`. The tool choice is driven by surface words in the
question, and this is the case that shows it.

**4. `fixed_rag`'s divergent failures are confident and wrong.** On `d01` it
retrieved a passage, found `11.32%`, and reported it as the accuracy on
EthanolLevel. The number is real; it is a relative improvement, not an
accuracy. Every citation check passes. See the example in
[README.md](README.md#examples).

## Which tool the agent chose

11 questions have a single correct tool recorded in `questions.yaml`.

| | |
|---|---|
| right tool chosen | **10 / 11** |
| wrong | 1 (`f01`, routed to `query_claims`) |

Per class: 3/3 answerable, 4/4 divergent, 2/2 prose, 1/2 figure.

**One honest note on arguments.** On `u04` (Castor, a method not in the
corpus) the model passed a method name that was not in the question. The
tool returned nothing and the agent abstained correctly, so the final answer
was right and the argument was invented. Tool choice is measured; argument
quality is not.

**`search_literature` never fired**, including on `u04` where searching
arXiv was the right next move. The agent abstains instead of escalating.

## Citation audit

`verify.py` checks every sentence of every answer against the evidence
records that the tools actually returned. No model is involved.

| system | unsupported sentences |
|---|---|
| `agent` | **0 of 48** |
| `fixed_rag` | 1 of 2 |

**This is a measurement, not an absence of one.** `sanity_check.py --stage
agent` runs 23 cases, four of which plant a failure and require it to be
caught: a fabricated citation, the right paper with the wrong page, a
fabricated value, and an unreadable citation shape. So the checker is known
to fire.

**What 0 of 48 does not mean.** It means every number in the agent's answers
was traceable to a record a tool returned. It does not mean the answers are
correct. `fixed_rag`'s `d01` answer passes the audit and is still wrong.
Traceability and correctness are different properties, and only the first is
checked automatically.

## Hold-out test

Each question's gold papers are removed from all three retrieval paths, then
the question is asked again. If a system still answers, it answered from
model memory, not from evidence.

| system | correct, normal | correct, hold-out |
|---|---|---|
| `llm_only` | 4 | 4 |
| `fixed_rag` | 7 | 4 |
| `fixed_claims` | 11 | 4 |
| `agent` | 14 | 4 |

All four systems drop to 4, which is exactly the four unanswerable
questions. On the other eleven, every system abstains. **No memorisation.**
Tool choice is unchanged under hold-out, so the routing is driven by the
question, not by what happened to come back.

**One implementation note, because it changes whether this test is
sound.** The exclusion happens **inside the tools**, before text is built.
The first version filtered the finished tool output, which left
`query_claims`' summary header in place — and that header states the range
over the rows it had just removed. The test reported a leak that did not
exist. Filtering output is not a hold-out.

## Data analysis

The claim store is 1,307 claims. This part asks what actually drives a
reported accuracy, using `analysis.py`. Run on all rows and again on the
shared subset (datasets measured by more than one paper).

**Variance explained, eta squared:**

| factor | all rows | shared only |
|---|---|---|
| dataset | 0.717 | 0.632 |
| method | 0.090 | 0.040 |
| **method within a dataset** | **0.147** | **0.109** |

**Held-out prediction.** Ridge regression on one-hot dataset and method,
with `GroupKFold` holding out whole papers:

| | all rows | shared only |
|---|---|---|
| R² gain from adding method | +0.025 | +0.098 |

**What this means.** The dataset explains most of the spread — about 6 to 7
times more than the method does. So a headline accuracy mostly tells you
which benchmark was used. The marginal number is the third row: once the
dataset is fixed, the method still explains 11 to 15% of what is left. That
is the honest size of the method effect in this corpus.

**Why `GroupKFold` by paper.** Rows from one paper share a template and a
protocol. With a random split, rows from the same table land on both sides
and the model learns the paper, not the method. Holding out whole papers
removes that leak, and it is why the R² gain is small.

**Both views are reported on purpose.** "All rows" includes datasets only
one paper measures, where method and dataset cannot be separated. "Shared
only" is the fair comparison and has fewer rows. They disagree in the same
direction, which is the useful part.

## Limitations

Ordered by how much they would change the conclusions.

**1. The question set is the main limitation.** 15 questions, written by the
same person who built the system, from stubs the system itself produced. So
the questions are drawn from what the claim store captured. A question about
a table the extractor missed was never asked. The whole evaluation is
conditional on the store's coverage, and the store covers 20 of 361 tables.

With 15 questions, one question is 6.7 points. The gap between 11 and 14 is
three questions. The direction is clear — no fixed pipeline answers both
classes — but no confidence interval is attached to any number here, and
none should be read in.

**2. "Divergent" is really spread, and it is not a conflict.** The detector
fires when values for one (dataset, metric) span more than 0.02. **Zero
cells in this corpus are reported by more than one paper.** So every
divergence found is a spread *within* one paper's table, usually across its
baselines. That is not two sources disagreeing; it is a table of methods.
The robustness-to-conflicting-evidence behaviour is therefore demonstrated
on spread, not on conflict, and the corpus contains no true conflict to test
it on.

**3. The divergent result is confounded.** The instruction to report a range
lives inside `query_claims`' own output. `fixed_claims` has no corrective
check and also scores 4/4 on divergent questions. So the tool text, not the
agent loop, is doing most of that work. A fair test needs a variant with the
header removed, and that was not run.

**4. No protocol is captured, so the construct is shaky.** Claims have no
split, no number of runs, no averaging method. Two claims with the same
method, dataset and metric may not be measuring the same thing. The
analysis treats them as comparable, and the eta-squared numbers inherit
that assumption.

**5. Retrieval is genuinely weak on numeric questions**, 0.00–0.12 recall at
k=5. The system works around it by routing to the claim store instead of
fixing it. That is a defensible engineering choice and it is still a
measured weakness in the RAG component.

**6. Claim-store precision is spot-checked, not measured.** Several tables
were opened and compared against their claims by hand and matched. There is
no annotated sample and no error rate. The 23% rejection rate of the
name-grounding check shows the raw model output needed heavy filtering,
which is a reason to want that number and not a substitute for it.

**7. Multi-step behaviour is unexercised.** Every one of the 15 questions
was answered with exactly one tool call. The six-step budget, the chaining,
and `search_literature` were never used. "Agentic" here means tool choice
plus a corrective check, not planning.

**8. arXiv only.** No venue signal, no peer-review signal, and preprint
tables can differ from camera-ready tables. Part of the measured spread may
be version difference rather than real variation.

**9. The audit cannot check prose, and has never caught a real
fabrication.** A sentence with a citation and no number passes
automatically. In 15 questions the checker fired only on planted failures.
Either there were none to catch, or it is too weak at this scale to find
one.

**10. Single model, single run.** `qwen2.5:7b` at temperature 0, one run per
question, no seed sweep. Nothing here separates a property of the design
from a property of this model.

## What I would do next, in order

1. Label gold **chunks**, not just gold papers, so retrieval is measured
   where it actually fails.
2. Try ColBERTv2 or SPLADE on the numeric questions. That is the specific
   fix for the specific failure.
3. Run `fixed_claims` with the range instruction removed, to de-confound the
   divergent result.
4. Grow the question set to about 60, written from a sample of tables rather
   than from the store, so the coverage bias is visible.
5. Hand-annotate 100 claims against their PDFs for a real precision number.
