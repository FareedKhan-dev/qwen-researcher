"""scripts/stale_searches.py: how often a teacher or a trained 30B model searches without finding anything new.

The measure of notes/hypotheses_amendment5.md, applied to two sets of records we did not make:
OpenResearcher-30B's 830 published BrowseComp-Plus questions, and the 800 lessons our student trains on.
Their records hold rendered result pages, so a document is known by its title and domain. Ids and counts only.

    .venv/Scripts/python.exe scripts/stale_searches.py     ->  runs/data/stale_searches.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from qrkit import config, released  # noqa: E402
from qrkit.agent import stale_searches  # noqa: E402
from qrkit.browser.validate import LOGS, page_items  # noqa: E402


def shown_by(pages: list[str]) -> list[set]:
    """The (title, domain) pairs on every page of search results, in order."""
    return [{(it["title"], it["domain"]) for it in page_items(p)} for p in pages if "Search Results" in p[:400]]


def their_test() -> list[dict]:
    out = []
    for shard in sorted(LOGS.glob("node_0_shard_*.jsonl")):
        for line in shard.open(encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                out.append({"id": str(d["qid"])} | stale_searches(shown_by([m.get("content") or "" for m in d["messages"] if m["role"] == "tool"])))
    return out


def lessons() -> list[dict]:
    order = json.loads((config.RUNS / "data" / "selection.json").read_text(encoding="utf-8"))["train_order"]
    want = {tuple(k) for k in order}
    out = []
    for row in released.iter_rows((42, 43)):
        key = (int(row["qid"]), int(row["seed"]))
        if key in want:
            out.append({"id": f"{key[0]}/{key[1]}"} | stale_searches(shown_by([released.text_of(m) for m in row["messages"] if m["role"] == "tool"])))
    return out


def main() -> None:
    sets = {"openresearcher_30b": their_test(), "lessons": lessons()}
    (config.RUNS / "data" / "stale_searches.json").write_text(json.dumps(sets), encoding="utf-8")
    for name, rows in sets.items():
        longest = np.array([r["longest"] for r in rows])
        print(f"  {name:<20} {len(rows)} questions, {sum(r['searches'] for r in rows):,} searches, {sum(r['stale'] for r in rows) / max(1, sum(r['searches'] for r in rows)):.1%} bring nothing new, "
              f"stuck on {sum(r['stuck'] for r in rows)}, longest run {longest.max()} (median {np.median(longest):.0f})")


if __name__ == "__main__":
    main()
