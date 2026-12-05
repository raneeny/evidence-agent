"""The agent loop, and the two baselines it is compared against.

Three systems live in one file so the evaluation shares a model, a base
prompt and a cache:

  llm_only   - no tools, no retrieval. Tests what the model knows alone.
  fixed_rag  - one forced text retrieval, then answer. A pipeline.
  agent      - chooses its own tools, step by step, and is corrected by
               verify.evidence_status when the evidence is thin or disagrees.

The difference between fixed_rag and agent is where control flow is decided:
fixed_rag runs a predetermined sequence, agent decides at runtime from what
the previous step returned.
"""

import argparse
import hashlib
import json
import pathlib

import requests

import tools
import verify

MODEL = "qwen2.5:7b"
ENDPOINT = "http://localhost:11434/api/chat"
MAX_STEPS = 6
TIMEOUT = 300

# Rule 2 is written as an instruction to copy, not as a template to fill in.
# An earlier version read "(paper_id pNN)" and the model copied the words
# "paper_id" literally into every citation, which made the answers
# unciteable while every automated metric still passed.
SYSTEM = """You answer questions about a corpus of time series classification papers.

Rules:
1. Answer only from what the tools return. You have no other knowledge of
   this corpus.
2. 2. Every number and every statement you take from a paper must carry its
   source in parentheses, copied character for character from the tool's
   line. The tool prints it as (2305.16642v1 p20), so you write
   (2305.16642v1 p20). Never write the words paper_id, dataset or metric in
   an answer, and never write a citation the tool did not print.
3. If the evidence gives different values for the same dataset and metric,
   report the range and attribute each value to its own paper and method.
   Do not pick one number and present it as the answer.
4. If the tools return nothing relevant, say that the corpus does not answer
   the question. Never fall back on what you remember.
5. When you have enough evidence, give the final answer as plain text with
   no further tool calls.
   
Choosing a tool:
- query_claims: a reported number for a dataset or a method.
- retrieve_text: anything else. Definitions, how a method works, what a
  paper does or claims.
- inspect_figure: when the answer is likely inside a figure or table image.
- run_python: to compute over claim values, such as a gap or a mean.
- search_literature: only when the local corpus has nothing.

6. Always call at least one tool before you answer. Never answer from
   memory without looking first.
7. Only use argument values that appear in the question. Never invent a
   dataset, method or metric that the question did not name.
   """

NO_TOOLS_SYSTEM = """You answer questions about time series classification.

You have no tools and no documents. If you do not know a value, say so
rather than guessing. If you report a number, say which paper it comes from
and that you are reporting it from memory."""

FIXED_RAG_SYSTEM = """You answer questions using only the passages provided.

Every number you report must carry its source in parentheses, copied
character for character from the passage, as in (2305.16642v1 p20). Never
write the word paper_id. If the passages do not contain the answer, say so.
Do not use knowledge from outside the passages."""


def cache_key(messages, model, schemas=None):
    """In: the message list, the model name, and the tool schemas. Does:
    hashes them together. Returns: a short stable string.

    The schemas are part of the key. A tool description changes what the
    model does, so a cached reply from an older description must not be
    reused."""
    blob = json.dumps({"model": model, "messages": messages,
                       "tools": schemas}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]

def chat(messages, schemas, cache_dir, model=MODEL):
    """In: the conversation so far, the tool schemas (None to forbid tools),
    and a cache directory. Does: sends one turn to the local model, reusing
    a cached reply when this exact conversation was sent before.
    Returns: the model's message dict - "content", maybe "tool_calls"."""
    path = None
    if cache_dir:
        path = pathlib.Path(cache_dir) / f"chat-{cache_key(messages, model, schemas)}.json"
        if path.exists():
            return json.loads(path.read_text())

    payload = {"model": model, "messages": messages, "stream": False,
               "keep_alive": "10m", "options": {"temperature": 0}}
    if schemas:
        payload["tools"] = schemas

    response = requests.post(ENDPOINT, json=payload, timeout=TIMEOUT)
    response.raise_for_status()
    reply = response.json()["message"]

    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(reply))
    return reply


def tool_requests(reply):
    """In: a model message. Does: pulls out the tool calls, accepting
    arguments either as a dict or as a JSON string, because the model is not
    consistent about which it sends. Returns: list of (name, arguments)."""
    requested = []
    for call in reply.get("tool_calls") or []:
        function = call.get("function", {})
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        requested.append((function.get("name"), arguments))
    return requested


def result(question, answer, evidence, trace, steps):
    """In: the pieces of a finished run. Does: packs them, and grades the
    evidence one last time. Returns: the dict every system returns, so the
    evaluation can treat all three the same way."""
    return {"question": question, "answer": answer, "evidence": evidence,
            "trace": trace, "steps": steps,
            "status": verify.evidence_status(evidence)}


def run(question, cache_dir=None, max_steps=MAX_STEPS):
    """In: a question, a cache directory, a step budget. Does: lets the
    model call tools until it answers or the budget runs out, grading the
    evidence after every step and correcting it when the evidence is missing
    or divergent. Returns: the standard result dict.

    An empty answer means the agent never produced one, which is a different
    failure from producing a wrong one, so it is not scored as an attempt."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    evidence, trace, nudged = [], [], set()

    for step in range(max_steps):
        reply = chat(messages, tools.SCHEMAS, cache_dir)
        requested = tool_requests(reply)

        if requested:
            messages.append(reply)
            for name, arguments in requested:
                called = tools.call_tool(name, arguments)
                trace.append({"step": step + 1, "tool": name, "arguments": arguments})
                evidence.extend(called["evidence"])
                messages.append({"role": "tool", "name": name,
                                 "content": called["text"]})

            # The corrective step. Appended to the last tool result, not sent
            # as a new user turn: inserting a user turn between the tool
            # result and the model's reply breaks the chat template's
            # assistant -> tool -> assistant sequence, and the model then
            # returned neither a tool call nor any text.
            status, nudge = verify.correction(evidence)
            if nudge and status not in nudged:
                nudged.add(status)
                messages[-1]["content"] += f"\n\n[evidence check: {status}] {nudge}"
                trace.append({"step": step + 1, "correction": status})
            continue

        answer = (reply.get("content") or "").strip()
        if answer:
            return result(question, answer, evidence, trace, step + 1)

        # Neither a tool call nor any text. Silence is not an answer: record
        # it and spend a step asking plainly.
        trace.append({"step": step + 1, "correction": "empty reply"})
        messages.append({"role": "user",
                         "content": "Give your final answer now, as plain text. "
                                    "Use only what the tools returned. If no "
                                    "tool returned relevant evidence, say that "
                                    "the corpus does not answer the question."})

    final = chat(messages, None, cache_dir)
    answer = (final.get("content") or "").strip()
    if final.get("tool_calls") or not answer:
        answer = ""
    trace.append({"step": max_steps, "correction": "step limit reached"})
    return result(question, answer, evidence, trace, max_steps)


def answer_llm_only(question, cache_dir=None):
    """In: a question. Does: asks the model with no tools and no documents.
    Returns: the standard result dict, with no evidence."""
    messages = [{"role": "system", "content": NO_TOOLS_SYSTEM},
                {"role": "user", "content": question}]
    reply = chat(messages, None, cache_dir)
    answer = (reply.get("content") or "").strip()
    return result(question, answer, [], [], 1)


def answer_fixed_rag(question, cache_dir=None, top_k=5):
    """In: a question. Does: retrieves text once, then answers from it, with
    no chance to retrieve again or to choose a different tool.
    Returns: the standard result dict."""
    retrieved = tools.call_tool("retrieve_text", {"query": question, "top_k": top_k})
    messages = [
        {"role": "system", "content": FIXED_RAG_SYSTEM},
        {"role": "user",
         "content": f"Passages:\n{retrieved['text']}\n\nQuestion: {question}"},
    ]
    reply = chat(messages, None, cache_dir)
    answer = (reply.get("content") or "").strip()
    trace = [{"step": 1, "tool": "retrieve_text", "arguments": {"query": question}}]
    return result(question, answer, retrieved["evidence"], trace, 1)

def answer_fixed_claims(question, cache_dir=None):
    """In: a question. Does: one forced query_claims call, with arguments
    chosen by the model from the same system prompt the agent uses, then an
    answer. Returns: the standard result dict.

    This exists to de-confound the comparison. `agent` differs from
    `fixed_rag` in two ways at once - runtime control flow, and access to
    the structured claim store. This system has the same store access, the
    same prompt and the same tool as the agent, but exactly one step, no
    choice of tool and no corrective check. The only remaining difference
    from `agent` is control flow."""
    def named(schema, want):
        function = schema.get("function", {})
        return (function.get("name") or schema.get("name")) == want

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    only_claims = [s for s in tools.SCHEMAS if named(s, "query_claims")]

    reply = chat(messages, only_claims, cache_dir)
    requested = tool_requests(reply)
    evidence, trace = [], []

    if requested:
        messages.append(reply)
        _, arguments = requested[0]
        called = tools.call_tool("query_claims", arguments)
        trace.append({"step": 1, "tool": "query_claims", "arguments": arguments})
        evidence.extend(called["evidence"])
        messages.append({"role": "tool", "name": "query_claims",
                         "content": called["text"]})

    final = chat(messages, None, cache_dir)
    answer = (final.get("content") or "").strip()
    if final.get("tool_calls"):
        answer = ""
    return result(question, answer, evidence, trace, 2)

SYSTEMS = {"llm_only": answer_llm_only,
           "fixed_rag": answer_fixed_rag,
           "fixed_claims": answer_fixed_claims,
           "agent": run}

def main():
    parser = argparse.ArgumentParser(description="Answer one question with one system.")
    parser.add_argument("question")
    parser.add_argument("--system", default="agent", choices=list(SYSTEMS))
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--out", help="write the result dict here as JSON")
    args = parser.parse_args()

    answered = SYSTEMS[args.system](args.question, cache_dir=args.cache)

    print(f"system: {args.system}   steps: {answered['steps']}"
          f"   evidence: {len(answered['evidence'])}"
          f"   status: {answered['status']}")
    for entry in answered["trace"]:
        if "tool" in entry:
            print(f"  step {entry['step']}: {entry['tool']} {entry['arguments']}")
        else:
            print(f"  step {entry['step']}: correction -> {entry['correction']}")
    print()
    print(answered["answer"] or "(no answer produced)")

    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(answered, indent=2))
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()