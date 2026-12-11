"""qrkit/released.py: read OpenResearcher's released trajectories and measure them.

The release holds one parquet folder per seed. Each row is one question answered once by GPT-OSS-120B in
the Harmony format: system, developer, user, then analysis messages, calls addressed to `browser.*`, tool
results, and one final message. Rows are streamed one row group at a time, because the full messages of
12,204 rows would not fit comfortably in memory.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

from . import config

DATASET = config.RAW / "or_dataset"
CALL_RECIPIENTS = set(config.TOOL_NAMES)
# every (role, channel, recipient) a well-formed trajectory may contain
EXPECTED = {
    ("system", None, None), ("developer", None, None), ("user", None, None),
    ("assistant", "analysis", None), ("assistant", "commentary", None), ("assistant", "final", None),
    *(("assistant", "analysis", r) for r in CALL_RECIPIENTS),
    *(("assistant", "commentary", r) for r in CALL_RECIPIENTS),
    ("tool", "analysis", "assistant"), ("tool", "commentary", "assistant"),
}
EXACT_ANSWER = re.compile(r"exact\s+answer\**\s*[:：]\s*\**\s*(.+)", re.IGNORECASE)
ATTACHED_FILE = re.compile(r"/home/|\b(?:attached|excel|csv|xlsx|pdf|docx|pptx|json|jsonld|png|jpg|mp3|wav)\s+file\b"
                           r"|\bfile\s+'[^']*\.[a-z0-9]{2,5}'", re.IGNORECASE)


def seed_files(seed: int) -> list[Path]:
    """The parquet files of one seed, in order."""
    files = sorted((DATASET / f"seed_{seed}").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files for seed {seed} under {DATASET}")
    return files


def iter_rows(seeds=(42, 43), columns: list[str] | None = None) -> Iterator[dict]:
    """Yield rows one at a time, with the seed attached, reading one row group at a time."""
    for seed in seeds:
        for path in seed_files(seed):
            pf = pq.ParquetFile(path)
            for g in range(pf.metadata.num_row_groups):
                for row in pf.read_row_group(g, columns=columns).to_pylist():
                    row["seed"] = seed
                    yield row


def read_row(qid: int, seed: int) -> dict:
    """One trajectory by question id and seed, without reading the rest of its file into Python."""
    for path in seed_files(seed):
        rows = pq.read_table(path, filters=[("qid", "==", qid)]).to_pylist()
        if rows:
            return {**rows[0], "seed": seed}
    raise KeyError(f"no row for question {qid} in seed {seed}")


def text_of(message: dict) -> str:
    """All text parts of one message, joined."""
    return "".join((part or {}).get("text") or "" for part in message.get("content") or [])


def outline(row: dict) -> list[tuple]:
    """One line per message: index, role, channel, recipient, name, characters."""
    return [(i, m["role"], m["channel"], m["recipient"], m["name"], len(text_of(m)))
            for i, m in enumerate(row["messages"])]


def malformed(row: dict) -> list[tuple]:
    """Messages whose (role, channel, recipient) is outside the expected set, such as a call written into the
    wrong channel (`channel browser.open`, `recipient assistant<|channel|>analysis`)."""
    return [(i, m["role"], m["channel"], m["recipient"]) for i, m in enumerate(row["messages"])
            if (m["role"], m["channel"], m["recipient"]) not in EXPECTED]


def exact_answer(final_text: str) -> str | None:
    """The text after 'Exact Answer:' in a final message, markdown allowed, or None."""
    hit = EXACT_ANSWER.search(final_text or "")
    if not hit:
        return None
    return hit.group(1).strip().strip("*").strip() or None


def trajectory_stats(row: dict) -> dict:
    """Counts and sizes of one trajectory, measured in characters (tokens come later, from the tokenizer)."""
    msgs = row["messages"]
    calls, errors, not_found = Counter(), 0, 0
    chars = Counter()
    final_text, finals = "", 0
    for m in msgs:
        t = text_of(m)
        role, channel, recipient = m["role"], m["channel"], m["recipient"]
        if role in ("system", "developer", "user"):
            chars["prompt"] += len(t)
        elif role == "tool":
            chars["tool"] += len(t)
            if t.startswith("Error"):
                errors += 1
                not_found += "not found in corpus" in t
        elif recipient in CALL_RECIPIENTS:
            calls[recipient.split(".")[1]] += 1
            chars["call"] += len(t)
        elif channel == "final":
            finals += 1
            final_text = t
            chars["final"] += len(t)
        else:
            chars["analysis"] += len(t)
    question, answer = row.get("question") or "", row.get("answer") or ""
    gold = re.sub(r"^\\boxed\{(.*)\}$", r"\1", answer.strip())
    return {
        "qid": int(row["qid"]), "seed": row.get("seed"), "status": row.get("status"),
        "messages": len(msgs), "search": calls["search"], "open": calls["open"], "find": calls["find"],
        "calls": sum(calls.values()), "tool_errors": errors, "not_found": not_found,
        "malformed": len(malformed(row)), "finals": finals,
        "exact_answer": exact_answer(final_text), "gold": gold, "gold_chars": len(gold),
        "boxed": answer.strip().startswith("\\boxed{"), "attached_file": bool(ATTACHED_FILE.search(question)),
        "chars_prompt": chars["prompt"], "chars_analysis": chars["analysis"], "chars_call": chars["call"],
        "chars_tool": chars["tool"], "chars_final": chars["final"], "chars_total": sum(chars.values()),
    }
