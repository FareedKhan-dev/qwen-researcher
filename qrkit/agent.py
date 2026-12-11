"""qrkit/agent.py: read what the model wrote in one turn, and run whole episodes.

A turn is the text the model generates after `<think>\\n`: its reasoning, `</think>`, then either an answer
or one call. Only a call after `</think>` counts; a call written inside the thinking is ignored and counted.
Qwen3.5 writes calls in XML (`<function=name>` with `<parameter=key>` blocks); JSON calls are accepted too.
Parameter values arrive as text, so they are coerced back to the types the tool schema declares.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Callable

from . import config, template

_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in config.TOOLS}
_CALL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def coerce(name: str, key: str, value):
    """Turn a parameter's text back into the type the tool schema declares."""
    spec = _SCHEMAS.get(name, {}).get(key)
    if spec is None or not isinstance(value, str):
        return value
    kind = spec.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    text = value.strip()
    if "number" in kinds and re.fullmatch(r"-?\d+", text):
        return int(text)
    if "number" in kinds and "string" not in kinds and re.fullmatch(r"-?\d+\.\d*", text):
        return float(text)
    if "boolean" in kinds and text.lower() in ("true", "false"):
        return text.lower() == "true"
    return value


def _parse_block(block: str) -> tuple[str, dict] | None:
    """One call from the inside of a <tool_call> block, XML first, then JSON."""
    fn = _FUNCTION.search(block)
    if fn:
        name = fn.group(1).strip()
        args = {k: coerce(name, k, v) for k, v in _PARAMETER.findall(fn.group(2))}
        return name, args
    try:
        obj = json.loads(block.strip())
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("name"), str):
        args = obj.get("arguments") or obj.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if isinstance(args, dict):
            return obj["name"], {k: coerce(obj["name"], k, v) for k, v in args.items()}
    return None


def parse_turn(text: str) -> dict:
    """Split one generated turn into reasoning, answer text and calls.

    Returns reasoning, content (the text after `</think>` with any call blocks removed), calls as
    (name, arguments) pairs, whether `</think>` was reached, how many calls sat inside the thinking, and how
    many call blocks could not be parsed.
    """
    closed = "</think>" in text
    reasoning, after = (text.split("</think>", 1) if closed else (text, ""))
    calls, unparsed = [], 0
    for block in _CALL_BLOCK.findall(after):
        parsed = _parse_block(block)
        if parsed is None:
            unparsed += 1
        else:
            calls.append(parsed)
    content = _CALL_BLOCK.sub("", after).strip()
    return {"reasoning": reasoning.strip(), "content": content, "calls": calls, "think_closed": closed,
            "calls_in_think": len(_CALL_BLOCK.findall(reasoning)), "unparsed": unparsed}


# ---- whole episodes --------------------------------------------------------------------------------------

# generate(prompt_ids, max_new_tokens) -> (generated_ids, stop_id or None, finish_reason), where
# finish_reason is "stop" when a stop token ended the turn and "length" when the token limit did
Generate = Callable[[list[int], int], tuple[list[int], int | None, str]]
_SPECIAL_TAIL = re.compile(r"(?:<\|im_end\|>|<\|endoftext\|>)+\s*$")


class StopEpisode(Exception):
    """Raised by `generate` to end an episode from outside (the time box closed, the server failed)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def settled_end(row: dict) -> str:
    """How a recorded episode ended, with the labels of three corner cases put right (D25, D26).

    The test ran before `run_episode` checked the token budget between two tries of a turn. When one try used
    up the question's last tokens, the next asked the server for none, and its refusal was recorded as a
    server error: that is the token cap. And "empty turns" covers every turn that could not be used, although
    most were cut off in mid-sentence: at the limit of one turn (an endless turn), or sooner, because the
    context had no more room (the context cap).
    """
    last = (row.get("turns") or [{}])[-1]
    if row["end"].startswith(("server error", "empty turns")) and row["generated_tokens"] >= config.MAX_GENERATED_PER_QUESTION:
        return "token cap"
    if row["end"] == "empty turns" and last.get("finish") == "length":
        return "endless turn" if last["tokens"] >= config.MAX_NEW_TOKENS_PER_TURN else "context cap"
    return row["end"].split(":")[0]


STUCK_AFTER = 10  # searches in a row that bring nothing new (amendment 5)


def stale_searches(shown: list[set]) -> dict:
    """How often the searches of one question bring nothing new.

    `shown` holds the documents each search returned, in order. A search brings nothing new when earlier
    searches on the same question already returned all of them. A model is stuck on a question when at
    least STUCK_AFTER searches in a row bring nothing new. `start` is the first search of the longest such
    run, counted from 1 (0 when there is none).
    """
    seen, stale, run, longest, start = set(), 0, 0, 0, 0
    for k, docs in enumerate(shown, start=1):
        if docs <= seen:
            stale, run = stale + 1, run + 1
            if run > longest:
                longest, start = run, k - run + 1
        else:
            run = 0
        seen |= docs
    return {"searches": len(shown), "stale": stale, "longest": longest, "start": start, "stuck": longest >= STUCK_AFTER}


def run_episode(messages: list[dict], generate: Generate, browser, *, max_turns: int = config.MAX_TURNS,
                max_new_tokens: int = config.MAX_NEW_TOKENS_PER_TURN, max_context: int = config.MAX_CONTEXT,
                max_generated: int = config.MAX_GENERATED_PER_QUESTION, resamples: int = config.EMPTY_TURN_RESAMPLES,
                wall_s: float = config.WALL_SAFETY_S, page_url: Callable[[], str] | None = None,
                clock: Callable[[], float] = time.time) -> dict:
    """Run one question to its end with the sealed rules.

    Each turn: generate from the growing token prompt; a call (only the first, and only after `</think>`)
    runs in the browser and its result is appended; a turn without a call ends the episode with its text as
    the answer. A turn with neither (including one cut by the token limit) is resampled up to `resamples`
    times from the same prompt, then the episode ends unanswered. Caps on turns, context and generated
    tokens do not depend on server load; the wall clock is only a safety net, read from `clock`, which may
    leave out time the episode spent waiting for room on the server.
    """
    tok = template.tokenizer()
    prompt = template.TokenPrompt(messages)
    started, clock_start, generated, turns = time.time(), clock(), 0, []
    calls, answer, end = Counter(), "", "turn cap"
    for _ in range(max_turns):
        budget = min(max_new_tokens, max_context - len(prompt.ids))
        if budget <= 0:
            end = "context cap"
            break
        if generated >= max_generated:
            end = "token cap"
            break
        if clock() - clock_start > wall_s:
            end = "wall clock"
            break
        tries = 0
        try:
            while True:
                if generated >= max_generated:  # the first try used up the question's tokens: none left for another
                    raise StopEpisode("token cap")
                ids, stop_id, finish = generate(prompt.ids, min(budget, max_generated - generated))
                generated += len(ids)
                tries += 1
                text = _SPECIAL_TAIL.sub("", tok.decode(ids, skip_special_tokens=False))
                parsed = parse_turn(text)
                empty = finish == "length" or (not parsed["calls"] and not parsed["content"])
                if not empty or tries > resamples:
                    break
        except StopEpisode as stop:
            end = stop.reason
            break
        record = {"t": round(time.time() - started, 2), "tokens": len(ids), "tries": tries, "finish": finish,
                  "think_closed": parsed["think_closed"],
                  "calls_in_think": parsed["calls_in_think"], "extra_calls": max(0, len(parsed["calls"]) - 1),
                  "unparsed": parsed["unparsed"]}
        if empty:
            record["kind"] = "empty"
            turns.append(record)
            end = "empty turns"
            break
        prompt.add_generation(ids, stop_id)
        if parsed["calls"]:
            name, args = parsed["calls"][0]
            result = browser.call(name, args)
            calls[name.split(".")[-1]] += 1
            record.update(kind="call", name=name, args=args, result_chars=len(result),
                          error=result.startswith(("Error", "An unexpected error", '{"error"', "Invalid")),
                          url=page_url() if page_url and name == "browser.open" else None)
            turns.append(record)
            prompt.add_result(result)
            continue
        answer = parsed["content"]
        record["kind"] = "answer"
        turns.append(record)
        end = "answered"
        break
    return {"answer": answer, "end": end, "turns": turns, "calls": dict(calls), "generated_tokens": generated,
            "prompt_tokens": len(prompt.ids), "seconds": round(time.time() - started, 2), "ids": list(prompt.ids)}


LINK = re.compile(r"【(\d+)†")  # a link as the browser writes it: 【number†title†site】


def pages_shown(ids) -> list[str]:
    """Every page the browser returned in one conversation, in order, cut out of its row of tokens."""
    text = template.tokenizer().decode([int(i) for i in ids])
    return re.findall(r"<tool_response>\n(.*?)\n</tool_response>", text, flags=re.S)


def on_screen(page: str, hits: list[str]) -> dict[int, str]:
    """Link number -> page id, for the results of a search that its first screen really showed."""
    return {k: hits[k] for k in sorted({int(x) for x in LINK.findall(page)}) if k < len(hits)}
