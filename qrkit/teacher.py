"""qrkit/teacher.py: a Qwen model on a chat API as the teacher in the offline loop (Part I of the notebook).

The student's test loop works on token ids. A hosted teacher speaks in chat messages, so it gets a loop of its
own, with the same system prompt, the same three browser functions and the same rule for ending: a turn without
a call is the answer. Every episode is kept in the student's training format as well, so the filters of Part F
can be run on it unchanged. The questions are from the released training set, never from BrowseComp-Plus.
"""

from __future__ import annotations

import copy
import time
from collections import Counter

from . import agent, config, convert

TO_API = {t["function"]["name"]: t["function"]["name"].replace(".", "_") for t in config.TOOLS}  # no dots in API names
FROM_API = {v: k for k, v in TO_API.items()}


def api_tools() -> list[dict]:
    """The browser's three functions as the chat API wants them."""
    tools = copy.deepcopy(config.TOOLS)
    for t in tools:
        t["function"]["name"] = TO_API[t["function"]["name"]]
    return tools


def run_chat_episode(client, model: str, question: str, browser, *, max_turns: int = 50, max_tokens: int = 8192,
                     temperature: float = 0.6, role: str = "teacher", run: str = "", draw: int = 0) -> dict:
    """One question from start to answer. Returns the conversation in the student's format, and how it went."""
    start = [{"role": "system", "content": convert.system_prompt()}, {"role": "user", "content": f"Question: {question}"}]
    talk, kept = list(start), list(start)  # what the API sees, and what a student could be trained on
    calls, turns, end, answer, t0 = Counter(), [], "turn cap", "", time.time()
    for _ in range(max_turns):
        rep = client.chat(model, talk, role=role, tools=api_tools(), thinking=True, max_tokens=max_tokens,
                          temperature=temperature, run=run, draw=draw)
        turn = {"tokens": (rep.usage or {}).get("completion_tokens", 0), "latency_s": round(rep.latency_s, 1),
                "prompt_tokens": (rep.usage or {}).get("prompt_tokens", 0)}
        if not rep.ok:
            turns.append(turn | {"kind": "empty"})
            end = f"no reply: {rep.error[:80]}"
            break
        if rep.tool_calls:
            c = rep.tool_calls[0]  # one call per turn, as in the released trajectories
            name = FROM_API.get(c["name"], c["name"])
            args = {k: agent.coerce(name, k, v) for k, v in c["arguments"].items()}  # "3" is link 3, as in the student's loop (D28)
            result = browser.call(name, args)
            calls[name.split(".")[-1]] += 1
            talk.append({"role": "assistant", "content": rep.text or "", "reasoning_content": rep.reasoning,
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["raw"] or "{}"}}]})
            talk.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            kept.append({"role": "assistant", "reasoning_content": (rep.reasoning or rep.text).strip(), "content": "",
                         "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]})
            kept.append({"role": "tool", "name": name, "content": result})
            turns.append(turn | {"kind": "call", "name": name, "args": args, "result_chars": len(result),
                                 "more_calls": len(rep.tool_calls) - 1,
                                 "error": result.startswith(("Error", "An unexpected error", '{"error"'))})
            continue
        answer, end = rep.text.strip(), "answered"
        kept.append({"role": "assistant", "reasoning_content": rep.reasoning.strip(), "content": answer})
        turns.append(turn | {"kind": "answer"})
        break
    return {"answer": answer, "end": end, "turns": turns, "calls": dict(calls), "messages": kept,
            "generated_tokens": sum(t["tokens"] for t in turns), "requests": len(turns), "seconds": round(time.time() - t0, 1)}
