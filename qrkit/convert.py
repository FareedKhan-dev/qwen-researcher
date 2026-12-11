"""qrkit/convert.py: turn a Harmony trajectory into Qwen3.5 chat messages, call by call.

Harmony keeps the teacher's reasoning in `analysis` messages, writes each call as an `analysis` message
addressed to `browser.search | open | find`, returns each result as a `tool` message, and ends with one
`final` message. Qwen3.5 keeps reasoning in `reasoning_content` and calls in `tool_calls`. So every call
becomes one assistant message (the analysis since the last result, plus the call) followed by one tool
message, and the final answer becomes one last assistant message. The system prompt is fixed: the answer
format the teacher was given, the browser description the teacher saw, and the same date line.
"""

from __future__ import annotations

import json

from . import config, released


class ConversionError(ValueError):
    """The trajectory cannot be converted faithfully; the reason says why."""


def system_prompt() -> str:
    """The one system prompt used for training and for evaluation."""
    return f"{config.ANSWER_FORMAT}\n\n{config.BROWSER_DESCRIPTION}\n\n{config.DATE_LINE}"


def _args(text: str) -> dict:
    """A call's arguments, which the teacher wrote as JSON."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConversionError(f"call arguments are not JSON: {exc.msg}") from None
    if not isinstance(value, dict):
        raise ConversionError("call arguments are not a JSON object")
    return value


def harmony_to_qwen(row: dict) -> list[dict]:
    """The Qwen3.5 messages of one released row, or ConversionError if it cannot be converted as is."""
    msgs = row["messages"]
    if [m["role"] for m in msgs[:3]] != ["system", "developer", "user"]:
        raise ConversionError("the first three messages are not system, developer, user")
    bad = released.malformed(row)
    if bad:
        raise ConversionError(f"{len(bad)} message(s) in an unexpected channel")
    out = [{"role": "system", "content": system_prompt()},
           {"role": "user", "content": released.text_of(msgs[2]).strip()}]
    thoughts: list[str] = []
    i = 3
    while i < len(msgs):
        m = msgs[i]
        text = released.text_of(m)
        if m["role"] == "assistant" and m["recipient"] in released.CALL_RECIPIENTS:
            name = m["recipient"]
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            if nxt is None or nxt["role"] != "tool" or nxt["name"] != name:
                raise ConversionError(f"a {name} call has no result after it")
            out.append({"role": "assistant", "reasoning_content": "\n\n".join(thoughts).strip(), "content": "",
                        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": _args(text)}}]})
            out.append({"role": "tool", "name": name, "content": released.text_of(nxt)})
            thoughts = []
            i += 2
            continue
        if m["role"] == "assistant" and m["channel"] == "final":
            if i != len(msgs) - 1:
                raise ConversionError("the final message is not the last message")
            out.append({"role": "assistant", "reasoning_content": "\n\n".join(thoughts).strip(),
                        "content": text.strip()})
            return out
        if m["role"] == "assistant" and m["channel"] in ("analysis", "commentary") and m["recipient"] is None:
            thoughts.append(text.strip())
            i += 1
            continue
        raise ConversionError(f"unexpected message at {i}: role {m['role']}, channel {m['channel']}")
    raise ConversionError("no final message")


def calls_of(messages: list[dict]) -> list[tuple[str, dict]]:
    """The (name, arguments) of every call, in order."""
    return [(tc["function"]["name"], tc["function"]["arguments"])
            for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
