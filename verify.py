"""Mechanical verification of an agent answer against its own evidence.

Nothing here calls a model. The generator is qwen2.5:7b; a judge from the
same family would share its failure modes, so every check below is string
and number comparison against the evidence records the agent itself
returned.

Two jobs:

  verify_answer   - audit a finished answer. Every citation must be readable
                    and point at a record the agent retrieved; every
                    reported value must appear in that evidence.
  evidence_status - grade the evidence gathered so far as supported /
                    divergent / missing, so the agent loop can choose a
                    corrective action.
"""

import argparse
import collections
import json
import re

# A citation as the tools write it, and as the model sometimes rewrites it.
# Parentheses are optional: on long attributed lists the model drops them
# and writes "0.9250 from DTWD in 1712.06428v1 p10". The value, paper and
# page are all correct there, so treating it as unverifiable would report a
# formatting deviation as a fabrication.
CITE = re.compile(
    r"\(?\s*(?:paper[_ ]?id[:=\s]*)?"
    r"([0-9]{4}\.[0-9]{4,5}v[0-9]+)"
    r"[,;\s]+p\.?\s*([0-9]+)\s*\)?",
    re.IGNORECASE)

# An arXiv id anywhere. Used twice: to keep an id's digits out of the number
# extraction, and to notice an id that CITE could not parse.
ARXIV_ID = re.compile(r"[0-9]{4}\.[0-9]{4,5}v[0-9]+")

# Decimals, and integers carrying a percent sign. Bare integers are ignored
# on purpose: "16 values", "two papers" and "step 3" are not reported values.
NUMBER = re.compile(r"\d+\.\d+%?|\d+%")

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

TOLERANCE = 0.005     # rounding slack when comparing a value to the evidence
DIVERGENCE = 0.02     # same spread threshold query_claims uses


def sentences(text):
    """In: answer text. Does: splits into lines first, so a bulleted list is
    audited one claim per line, then splits each line on sentence
    punctuation. Returns: list of non-empty sentences."""
    found = []
    for line in text.strip().splitlines():
        line = line.strip().lstrip("-*• \t").strip()
        if line:
            found.extend(part.strip() for part in SENTENCE_END.split(line)
                         if part.strip())
    return found

def citations(sentence):
    """In: one sentence. Does: finds every citation marker it can parse.
    Returns: list of (paper_id, page) with page as an int."""
    return [(paper, int(page)) for paper, page in CITE.findall(sentence)]


def strip_citations(sentence):
    """In: one sentence. Does: removes citation markers, then any arXiv id
    left over, so neither a page number nor the digits of an id can be read
    as a reported value. Returns: the cleaned sentence."""
    return ARXIV_ID.sub(" ", CITE.sub(" ", sentence))


def malformed_citation(sentence):
    """In: one sentence. Does: looks for an arXiv id that CITE could not
    parse. Returns: True if one is left over, meaning the model wrote a
    citation in a shape the verifier cannot read - which is not verifiable,
    so it cannot count as support."""
    return bool(ARXIV_ID.search(CITE.sub(" ", sentence)))


def numbers(sentence):
    """In: one sentence. Does: pulls out the tokens that look like reported
    values, after citations and ids are removed. Returns: list of floats,
    percent signs stripped."""
    return [float(token.rstrip("%"))
            for token in NUMBER.findall(strip_citations(sentence))]


def evidence_pages(evidence):
    """In: the agent's evidence list. Does: collects which paper and page
    pairs were actually retrieved. Returns: set of (paper_id, page)."""
    pages = set()
    for item in evidence:
        paper, page = item.get("paper_id"), item.get("page")
        if paper is not None and page is not None:
            pages.add((str(paper), int(page)))
    return pages


def evidence_values(evidence):
    """In: the evidence list. Does: collects every number the evidence
    actually contains - the value field of a claim record, plus any number
    written in a retrieved snippet. Returns: list of floats."""
    values = []
    for item in evidence:
        if isinstance(item.get("value"), (int, float)):
            values.append(float(item["value"]))
        for key in ("text", "snippet", "quote"):
            text = item.get(key)
            if isinstance(text, str):
                values.extend(float(token.rstrip("%"))
                              for token in NUMBER.findall(strip_citations(text)))
    return values


def matches(claimed, actual, tolerance=TOLERANCE):
    """In: a number from the answer and a number from the evidence. Does:
    compares them allowing for rounding and for the percent/fraction
    mismatch (98.71 against 0.9871). Returns: True if they are the same."""
    for scale in (1.0, 100.0, 0.01):
        scaled = actual * scale
        if abs(claimed - scaled) <= tolerance * max(1.0, abs(scaled)):
            return True
    return False

def check_sentence(sentence, pages, values):
    """In: one sentence, the retrieved (paper, page) set, and the evidence
    numbers. Does: checks that every citation is readable and resolves to
    something retrieved, and that every reported value appears in the
    evidence. Returns: dict with the status and the reasons behind it.

    supported    - cites evidence and nothing failed
    unsupported  - a citation is unreadable, or a citation or value is absent
    unattributed - states a value that traces to the evidence, but cites
                   nothing in this sentence
    no claim     - prose with no value and no citation
    """
    cited = citations(sentence)
    reported = numbers(sentence)
    bad_cites = [pair for pair in cited if pair not in pages]
    bad_values = [v for v in reported if not any(matches(v, a) for a in values)]
    unreadable = malformed_citation(sentence) and not cited

    if bad_cites or bad_values or unreadable:
        status = "unsupported"
    elif reported and not cited:
        status = "unattributed"
    elif cited:
        status = "supported"
    else:
        status = "no claim"

    return {"sentence": sentence, "status": status,
            "citations": cited, "values": reported,
            "bad_citations": bad_cites, "bad_values": bad_values,
            "unreadable_citation": unreadable}

def verify_answer(answer, evidence):
    """In: a finished answer and the evidence the agent gathered. Does: runs
    check_sentence over every sentence. Returns: (rows, status counts)."""
    pages, values = evidence_pages(evidence), evidence_values(evidence)
    rows = [check_sentence(s, pages, values) for s in sentences(answer)]
    return rows, collections.Counter(row["status"] for row in rows)


def claim_groups(evidence):
    """In: the evidence list. Does: groups claim records by what they
    measure - (dataset, metric), ignoring method. Returns: dict of that key
    to the list of values reported for it.

    Text-chunk evidence has none of these fields, so it produces no groups.
    That is why evidence_status cannot grade a text-only system."""
    groups = collections.defaultdict(list)
    for item in evidence:
        dataset, metric, value = item.get("dataset"), item.get("metric"), item.get("value")
        if dataset and metric and isinstance(value, (int, float)):
            groups[(dataset, metric)].append(float(value))
    return groups


def evidence_status(evidence, spread=DIVERGENCE):
    """In: the evidence gathered so far. Does: grades it so the loop can
    choose a corrective action. Returns: one of three strings.

    missing   - nothing was retrieved
    divergent - some (dataset, metric) carries values more than `spread`
                apart, so no single number answers the question
    supported - evidence exists and nothing checkable disagrees with itself.
                Over text-only evidence this is vacuous, not a verification.
    """
    if not evidence:
        return "missing"
    for values in claim_groups(evidence).values():
        if len(values) > 1 and max(values) - min(values) > spread:
            return "divergent"
    return "supported"


NEXT_TOOL = {
    "missing": "No evidence was retrieved for this question. Either try"
               " search_literature for papers outside the index, or say"
               " plainly that the indexed corpus does not answer it. Do not"
               " answer from memory.",
    "divergent": "The evidence disagrees with itself. Report the range and"
                 " attribute each value to its own paper and method rather"
                 " than giving a single number. Use run_python if you need"
                 " to summarise the spread.",
    "supported": "",
}


def correction(evidence):
    """In: the evidence so far. Does: grades it and looks up the instruction
    that follows. Returns: (status, message); message is "" when the
    evidence needs no corrective action."""
    status = evidence_status(evidence)
    return status, NEXT_TOOL[status]


def main():
    parser = argparse.ArgumentParser(description="Audit an agent answer against its evidence.")
    parser.add_argument("run", help="JSON file holding one agent result")
    args = parser.parse_args()

    with open(args.run) as handle:
        result = json.load(handle)

    evidence = result.get("evidence", [])
    rows, counts = verify_answer(result.get("answer", ""), evidence)
    status, message = correction(evidence)

    print(f"evidence status: {status}")
    if message:
        print(f"  would inject: {message[:70]}...")
    print(f"sentences: {dict(counts)}\n")

    for row in rows:
        print(f"[{row['status']}] {row['sentence'][:90]}")
        if row["unreadable_citation"]:
            print("    citation in an unreadable format")
        for paper, page in row["bad_citations"]:
            print(f"    citation not in evidence: {paper} p{page}")
        for value in row["bad_values"]:
            print(f"    value not in evidence: {value}")


if __name__ == "__main__":
    main()