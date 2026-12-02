# evidence-agent
An agentic system for question answering over the multivariate time-series
classification literature, where every claim carries an **evidence status**:
`supported`, `conflicting`, or `missing`. The status decides the agent's next
tool call, rather than the agent following a fixed retrieve-then-answer pipeline.

*(Built as a task for the L3S postdoc interview, December 2026.)*

## Motivation

Reported results in deep learning for time series are hard to compare across
papers: evaluation protocols, dataset versions and baselines differ. A question
answering system over this literature therefore has to handle three cases, not one:
evidence that supports an answer, evidence that is absent, and evidence that
disagrees with itself.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Also needs [Ollama](https://ollama.com) for the local model:

```bash
ollama pull qwen2.5:7b-instruct
```

## Run

```bash
python collect.py --out data --per-query 15     # find and download papers
python ingest.py --data data                    # PDFs -> chunks, tables, figures
python index.py --data data                     # build BM25 + dense index
python claims.py --data data                    # extract (task, dataset, metric, score)
python run.py ask "Does MiniRocket outperform ROCKET on the UEA archive?"
python run.py eval                              # evaluation harness
```

## Architecture

TODO: fill in once the agent loop is written.

## Evaluation

TODO: results table for the three systems.

## Limitations

TODO: be specific here. This section matters more than the feature list.

## Reproducibility

The PDFs are not committed. `data/papers.json` is, so the corpus can be
rebuilt by rerunning `collect.py`.

## Use of AI coding assistants

TODO: state plainly which parts were drafted with an assistant and where
the output was corrected.
