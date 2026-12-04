"""
Step 5b of the pipeline: the loop that decides which tool to use.

A plain tool-calling loop, written out rather than taken from a
framework, so every branch can be explained. The model is asked the
question with the tool schemas attached; if it returns a tool call, the
tool runs and its result goes back into the conversation; this repeats
until the model answers or the step limit is reached.

This file also holds the two weaker systems the agent is compared
against, because the comparison is only meaningful if all three share
the same prompt and the same model:

    answer_llm_only   no retrieval at all
    answer_fixed_rag  retrieve once, then answer
    run               the full agent, choosing tools as it goes

Run:
    python agent.py --data data --ask "what accuracy is reported on PenDigits"
    python agent.py --data data --ask "..." --mode fixed_rag
"""

import argparse
import hashlib
import json
import os
import time

import requests

import tools as tools_module

OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"
MAX_STEPS = 6

SYSTEM = """You answer questions about a collection of indexed research \
papers on time series classification.

Rules you must follow:

1. Use the tools. Do not answer from your own knowledge of the \
literature, even if you are confident. Only what the tools return counts \
as evidence.

2. Cite every factual claim with the paper id and page, like \
(2305.16642v1 p19). A sentence with a number in it and no citation is \
not acceptable.

3. If the tools return no evidence for the question, say so plainly: \
"The indexed papers do not contain evidence for this." Do not guess, and \
do not substitute a related fact for the one asked about. Saying you \
could not find it is a correct and useful answer.

4. If the evidence gives several different values, report the range and \
say which method and paper each value comes from. Never present one \
value as the answer when the evidence holds several. Different methods \
are expected to differ, so attribute rather than average.

5. A figure reading from the vision model is an interpretation, not \
something the paper states. You may mention it as a reading; do not cite \
it as a reported value.

Answer in a few sentences. Be specific and do not pad."""

NO_TOOLS_SYSTEM = """You answer questions about research papers on time \
series classification. You have no access to the papers. If you do not \
know an answer with certainty, say so plainly rather than guessing."""

FIXED_RAG_SYSTEM = SYSTEM + """

You have been given retrieved passages already and cannot search again. \
Answer from them alone."""


def cache_key(payload):
    """A stable filename for one model request."""
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def chat(messages, schemas=None, cache_dir="cache", timeout=300,
         model=MODEL):
    """One call to the model, cached on disk.

    The cache key covers the whole message list, so a repeated step in an
    evaluation run is free and an interrupted run resumes rather than
    restarting.
    """
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0},
        "messages": messages,
    }
    if schemas:
        payload["tools"] = schemas

    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"chat-{cache_key(payload)}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    response = requests.post(OLLAMA, json=payload, timeout=timeout)
    response.raise_for_status()
    message = response.json()["message"]

    with open(path, "w") as f:
        json.dump(message, f)
    return message


def tool_requests(message):
    """The tool calls in a model reply, as (name, arguments) pairs.

    Ollama puts arguments through as a dict, but a model sometimes emits
    them as a JSON string, so both are accepted.
    """
    requested = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        requested.append((function.get("name", ""), arguments))
    return requested


def run(question, data_dir="data", max_steps=MAX_STEPS, debug=False,
        cache_dir="cache"):
    """The agent: ask, run whichever tools it chooses, answer.

    Returns the answer, every piece of evidence gathered along the way,
    and the trace of tool calls -- the evidence is what verify.py checks
    the answer against, and the trace is what shows the agent chose its
    tools rather than following a fixed order.
    """
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    evidence, trace = [], []
    started = time.time()

    for step in range(max_steps):
        message = chat(messages, tools_module.SCHEMAS, cache_dir)
        requested = tool_requests(message)

        # No tool call means the model is answering. Its text content is
        # ignored while tool calls are present, because models often
        # narrate ("let me search for that") alongside the call.
        if not requested:
            return {
                "question": question,
                "answer": (message.get("content") or "").strip(),
                "evidence": evidence,
                "trace": trace,
                "steps": step,
                "seconds": round(time.time() - started, 1),
                "stopped": "answered",
            }

        messages.append(message)

        for name, arguments in requested:
            if debug:
                print(f"  step {step + 1}: {name}({arguments})")

            result = tools_module.call_tool(name, arguments, data_dir)
            evidence += result["evidence"]
            trace.append({"step": step + 1, "tool": name,
                          "arguments": arguments,
                          "evidence_count": len(result["evidence"])})

            # The tool name is written into the content because the role
            # alone does not say which tool produced which result.
            messages.append({
                "role": "tool",
                "content": f"{name} returned:\n{result['text']}",
            })

    # Out of steps. Ask once more with tools withheld, so the run ends
    # with an answer built from what was gathered rather than nothing.
    messages.append({
        "role": "user",
        "content": "Answer now from the evidence above. If it does not "
                   "support an answer, say so.",
    })
    final = chat(messages, None, cache_dir)
    answer = (final.get("content") or "").strip()

    # The reply can still carry a tool call, or be narration rather than
    # an answer. Reporting that as the answer would make a failure to
    # answer look like a wrong answer, which the evaluation must be able
    # to tell apart.
    if final.get("tool_calls") or not answer:
        answer = ""

    return {
        "question": question,
        "answer": answer,
        "evidence": evidence,
        "trace": trace,
        "steps": max_steps,
        "seconds": round(time.time() - started, 1),
        "stopped": "step_limit",
    }


def answer_llm_only(question, data_dir="data", cache_dir="cache", **_):
    """Baseline: no retrieval. Shows what retrieval contributes."""
    started = time.time()
    message = chat(
        [
            {"role": "system", "content": NO_TOOLS_SYSTEM},
            {"role": "user", "content": question},
        ],
        None,
        cache_dir,
    )
    return {
        "question": question,
        "answer": (message.get("content") or "").strip(),
        "evidence": [],
        "trace": [],
        "steps": 0,
        "seconds": round(time.time() - started, 1),
        "stopped": "answered",
    }


def answer_fixed_rag(question, data_dir="data", top_k=5, cache_dir="cache",
                     **_):
    """Baseline: retrieve once, then answer. Shows what the agent's own
    tool choice contributes over a fixed pipeline."""
    started = time.time()
    retrieved = tools_module.retrieve_text(question, data_dir, top_k)

    message = chat(
        [
            {"role": "system", "content": FIXED_RAG_SYSTEM},
            {"role": "user",
             "content": f"Question: {question}\n\n"
                        f"Retrieved passages:\n{retrieved['text']}"},
        ],
        None,
        cache_dir,
    )
    return {
        "question": question,
        "answer": (message.get("content") or "").strip(),
        "evidence": retrieved["evidence"],
        "trace": [{"step": 1, "tool": "retrieve_text",
                   "arguments": {"query": question},
                   "evidence_count": len(retrieved["evidence"])}],
        "steps": 1,
        "seconds": round(time.time() - started, 1),
        "stopped": "answered",
    }


SYSTEMS = {
    "agent": run,
    "fixed_rag": answer_fixed_rag,
    "llm_only": answer_llm_only,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--ask", required=True)
    parser.add_argument("--mode", default="agent", choices=list(SYSTEMS))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    result = SYSTEMS[args.mode](args.ask, args.data, debug=not args.quiet)

    print(f"\n--- {args.mode} | {result['steps']} steps | "
          f"{result['seconds']}s | {result['stopped']} ---")
    print(result["answer"])
    print(f"\nevidence gathered: {len(result['evidence'])}")
    for item in result["trace"]:
        print(f"  {item['step']}. {item['tool']} -> "
              f"{item['evidence_count']} evidence")