"""scripts/thoughts_per_call.py: how many of the teacher's thoughts stand before each call, and what unreadable
arguments look like.

Reads every trajectory of seeds 42 and 43 once. For rows that convert, counts the analysis messages between one
result and the next call. For rows whose arguments are not JSON, sorts the first bad argument text into a kind.
Writes runs/data/thoughts_per_call.json (counts and a few short argument texts from the released data).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import config, convert, released  # noqa: E402


def bad_kind(text: str) -> str:
    t = text.strip()
    if not t:
        return "nothing at all"
    if not t.startswith("{"):
        return "plain words, not an object"
    return "an object with a typing error"


def main() -> None:
    t0 = time.time()
    per_call, kinds, examples = Counter(), Counter(), {}
    rows = multi_rows = 0
    for row in released.iter_rows((42, 43), columns=["qid", "messages"]):
        if released.malformed(row):
            continue
        thoughts, counts, bad = 0, [], None
        for m in row["messages"][3:]:
            if m["role"] == "assistant" and m["recipient"] in released.CALL_RECIPIENTS:
                counts.append(thoughts)
                thoughts = 0
                if bad is None:
                    try:
                        convert._args(released.text_of(m))
                    except convert.ConversionError:
                        bad = released.text_of(m)
            elif m["role"] == "assistant" and m["channel"] != "final":
                thoughts += 1
        if bad is not None:
            k = bad_kind(bad)
            kinds[k] += 1
            if len(examples.setdefault(k, [])) < 3 and len(bad) < 160:
                examples[k].append({"qid": int(row["qid"]), "seed": row["seed"], "text": bad})
            continue
        rows += 1
        per_call.update(counts)
        multi_rows += any(c > 1 for c in counts)
    out = {"rows": rows, "rows_with_several_thoughts_before_a_call": multi_rows,
           "thoughts_before_a_call": {str(k): per_call[k] for k in sorted(per_call)},
           "bad_arguments": dict(kinds.most_common()), "examples": examples}
    path = config.RUNS / "data" / "thoughts_per_call.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  {rows:,} rows in {time.time() - t0:.0f} s")
    print(json.dumps(out, ensure_ascii=False, indent=0)[:2500])


if __name__ == "__main__":
    main()
