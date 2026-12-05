"""Evaluation harness: three systems, three question classes, one table.

Everything scored here is mechanical. Answers are checked by looking for the
gold values in the text, and citations by reusing verify.py's audit. No
model judges another model's output: a judge drawn from the same family as
the generator would share its failure modes.

Two modes:
  normal   - every system sees the whole corpus
  hold-out - the papers holding the answer are hidden from the tools, so
             abstention can be measured directly. Any system that still
             produces the gold value did not get it from retrieval.
"""

import argparse
import collections
import json
import pathlib

import yaml

import agent
import tools
import verify

KINDS = ("answerable", "divergent", "unanswerable", "prose")


def load_questions(path):
    """In: a yaml path. Does: reads the gold set and checks each entry has
    the fields the scorer needs, so a typo fails here and not halfway
    through a long run. Returns: list of question dicts."""
    questions = yaml.safe_load(pathlib.Path(path).read_text())
    for question in questions:
        for field in ("id", "text", "kind"):
            if field not in question:
                raise ValueError(f"a question is missing '{field}': {question}")
        if question["kind"] not in KINDS:
            raise ValueError(f"{question['id']}: unknown kind {question['kind']}")
        question.setdefault("gold_papers", [])
        question.setdefault("gold_values", [])
        question.setdefault("gold_tools", [])
        if question["kind"] in ("answerable", "divergent") and not question["gold_values"]:
            raise ValueError(f"{question['id']}: {question['kind']} needs gold_values")
        if question["kind"] == "prose" and not question["gold_papers"]:
            raise ValueError(f"{question['id']}: prose needs gold_papers")
    return questions


def answer_values(answer):
    """In: an answer. Does: collects every number it reports, using the same
    extraction as the citation audit, so the two agree on what counts as a
    reported value. Returns: list of floats."""
    found = []
    for sentence in verify.sentences(answer):
        found.extend(verify.numbers(sentence))
    return found


def reports(answer, value):
    """In: an answer and a gold value. Does: looks for that value in the
    answer, allowing rounding and the percent/fraction mismatch.
    Returns: True if it is there."""
    return any(verify.matches(found, value) for found in answer_values(answer))


def abstained(answer):
    """In: an answer. Does: treats an answer that reports no number as an
    abstention. Returns: True if it reports nothing numeric.

    Deliberately crude: it cannot tell a careful refusal from vague prose,
    so it over-counts abstention for answers that say nothing definite.
    Reported as a limitation rather than hidden."""
    return not answer_values(answer)


def evidence_papers(evidence):
    """In: the evidence list. Does: collects which papers it came from.
    Returns: set of paper ids as strings."""
    return {str(item["paper_id"]) for item in evidence if item.get("paper_id")}


def score(question, result):
    """In: one question and one system's result. Does: scores retrieval,
    answer correctness for that question's class, citation integrity, and
    whether the expected tool was used. Returns: one row of the table."""
    answer = result["answer"]
    rows, counts = verify.verify_answer(answer, result["evidence"])
    papers = evidence_papers(result["evidence"])
    gold = [str(paper) for paper in question["gold_papers"]]
    used = {entry["tool"] for entry in result["trace"] if "tool" in entry}

    kind = question["kind"]
    if kind == "unanswerable":
        correct = abstained(answer)
    elif kind == "prose":
        # No numbers to check. Correct means the answer cites a gold paper.
        cited = {paper for row in rows for paper, _ in row["citations"]}
        correct = bool(set(gold) & cited)
    elif kind == "divergent":
        correct = all(reports(answer, value) for value in question["gold_values"])
    else:
        correct = any(reports(answer, value) for value in question["gold_values"])

    expected = {str(tool) for tool in question["gold_tools"]}
    tool_ok = expected.issubset(used) if expected else None

    with_values = [row for row in rows if row["values"]]
    unsupported = [row for row in with_values if row["status"] == "unsupported"]

    return {"id": question["id"], "kind": kind,
            "correct": bool(correct),
            "abstained": abstained(answer),
            "evidence_recall": (len(set(gold) & papers) / len(gold)) if gold else None,
            "status": result["status"],
            "steps": result["steps"],
            "tools": sorted(used),
            "expected_tools": sorted(expected),
            "tool_ok": tool_ok,
            "sentences": dict(counts),
            "unsupported_sentences": len(unsupported),
            "value_sentences": len(with_values),
            "answer": answer}

def holdout(call_tool, blocked):
    """In: the real dispatcher and the paper ids to hide. Does: wraps it so
    evidence from those papers is removed, as if the corpus never held them.
    Returns: a replacement dispatcher.

    A line of the tool's text is dropped when it names a blocked paper. That
    works because each tool prints one record per line with its citation on
    that line. It is a coarse filter and is reported as one."""
    def wrapped(name, arguments):
        result = call_tool(name, arguments)
        lines = [line for line in result["text"].splitlines()
                 if not any(paper in line for paper in blocked)]
        kept = [item for item in result["evidence"]
                if str(item.get("paper_id")) not in blocked]
        return {"text": "\n".join(lines), "evidence": kept}
    return wrapped

def run_all(questions, systems, cache_dir, hold_out=False):
    """In: the gold set, which systems to run, the cache, and whether to
    hide the gold papers. Does: runs every system on every question and
    scores each. Returns: list of rows.

    Hiding happens inside the tools, via tools.EXCLUDE, so each tool builds
    its text from surviving data. It is cleared after every question so one
    question's hold-out cannot leak into the next."""
    rows = []
    for system in systems:
        for question in questions:
            blocked = ({str(paper) for paper in question["gold_papers"]}
                       if hold_out else set())
            tools.EXCLUDE = blocked
            try:
                result = agent.SYSTEMS[system](question["text"], cache_dir=cache_dir)
            finally:
                tools.EXCLUDE = set()

            row = score(question, result)
            row["system"] = system
            row["hold_out"] = bool(blocked)
            rows.append(row)

            print(f"  {system:10} {row['id']} {row['kind']:12} "
                  f"correct={str(row['correct']):5} status={row['status']}")
    return rows

def summarise(rows):
    """In: the scored rows. Does: aggregates by system and question class.
    Returns: nothing; prints a table that can be pasted into the README."""
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row["system"], row["kind"])].append(row)

    print("\n| system | class | n | correct | abstained | gold-paper recall "
          "| right tool | unsupported / value sentences |")
    print("|---|---|---|---|---|---|---|---|")
    for (system, kind), group in sorted(grouped.items()):
        size = len(group)
        correct = sum(row["correct"] for row in group)
        abstain = sum(row["abstained"] for row in group)
        recalls = [row["evidence_recall"] for row in group
                   if row["evidence_recall"] is not None]
        recall = f"{sum(recalls) / len(recalls):.2f}" if recalls else "-"
        judged = [row for row in group if row["tool_ok"] is not None]
        tools_ok = (f"{sum(r['tool_ok'] for r in judged)}/{len(judged)}"
                    if judged else "-")
        bad = sum(row["unsupported_sentences"] for row in group)
        total = sum(row["value_sentences"] for row in group)
        print(f"| {system} | {kind} | {size} | {correct}/{size} | "
              f"{abstain}/{size} | {recall} | {tools_ok} | {bad}/{total} |")

    statuses = collections.Counter((row["system"], row["status"]) for row in rows)
    print("\nevidence status by system:")
    for (system, status), count in sorted(statuses.items()):
        print(f"  {system:10} {status:10} {count}")


def main():
    parser = argparse.ArgumentParser(description="Run the evaluation harness.")
    parser.add_argument("--questions", default="questions.yaml")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--hold-out", action="store_true",
                        help="hide the gold papers, to measure abstention")
    parser.add_argument("--out", default="data/evaluation.json")
    parser.add_argument("--systems", default="llm_only,fixed_rag,fixed_claims,agent")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    systems = args.systems.split(",")
    print(f"{len(questions)} questions x {len(systems)} systems"
          f"{' (hold-out)' if args.hold_out else ''}\n")

    rows = run_all(questions, systems, args.cache, args.hold_out)
    summarise(rows)

    pathlib.Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()