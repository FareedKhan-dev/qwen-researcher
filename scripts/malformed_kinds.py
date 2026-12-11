"""scripts/malformed_kinds.py: what the released rows with a message in an unexpected channel actually hold.

Reads every trajectory of seeds 42 and 43 once, sorts each unexpected message into a kind, and checks whether a
tool result follows it. Writes runs/data/malformed_kinds.json (counts, plus one short example per kind from the
released data; no BrowseComp-Plus text is involved).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import config, released  # noqa: E402


def kind(role: str, channel: str | None, recipient: str | None) -> str:
    if (channel or "").startswith("browser."):  # the header was garbled: the tool's name sits in the channel
        return "a call filed as a tool message" if role == "tool" else "a call with the tool's name as its channel"
    if role == "assistant" and recipient:
        return "a call to a tool that does not exist"
    return "another misplaced message"


def main() -> None:
    t0 = time.time()
    rows_with, messages, followed = Counter(), Counter(), Counter()
    examples: dict[str, dict] = {}
    patterns = defaultdict(Counter)
    total = 0
    for row in released.iter_rows((42, 43), columns=["qid", "messages"]):
        total += 1
        msgs = row["messages"]
        seen = set()
        for i, role, channel, recipient in released.malformed(row):
            k = kind(role, channel, recipient)
            seen.add(k)
            messages[k] += 1
            patterns[k][f"channel {channel}, to {recipient}"] += 1
            answered = i + 1 < len(msgs) and msgs[i + 1]["role"] == "tool"
            followed[k] += answered
            text = released.text_of(msgs[i])
            if k not in examples and 0 < len(text) < 160 and not answered and i + 1 < len(msgs):
                examples[k] = {"qid": int(row["qid"]), "seed": row["seed"], "index": i, "channel": channel,
                               "recipient": recipient, "text": text,
                               "next": released.text_of(msgs[i + 1])[:240], "next_role": msgs[i + 1]["role"]}
        for k in seen:
            rows_with[k] += 1
    out = {"rows": total, "kinds": {k: {"rows": rows_with[k], "messages": messages[k], "followed_by_a_result": followed[k],
                                        "patterns": dict(patterns[k].most_common(4)), "example": examples.get(k)}
                                    for k, _ in rows_with.most_common()}}
    path = config.RUNS / "data" / "malformed_kinds.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  {total:,} rows read in {time.time() - t0:.0f} s")
    for k, v in out["kinds"].items():
        print(f"  {k:<42} {v['rows']:>5} rows {v['messages']:>6} messages, a result follows {v['followed_by_a_result']}  {v['patterns']}")


if __name__ == "__main__":
    main()
