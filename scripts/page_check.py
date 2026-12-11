"""scripts/page_check.py: does our browser show a page exactly as the teacher saw it?

Every `open` call of the released trajectories (seeds 42 and 43) whose page is in the two corpus shards we
downloaded, and which landed on the top of the page, is opened again in our own browser. The two texts are
compared byte for byte, apart from the cursor number in the first line, which counts the pages of a session.
Only training questions are involved. Writes runs/data/page_check.json.

    .venv/Scripts/python.exe scripts/page_check.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import config, released  # noqa: E402
from qrkit.browser.backend import Corpus, CorpusBackend  # noqa: E402
from qrkit.browser.render import Browser  # noqa: E402

HEADER = re.compile(r"^\[\d+\] (.*) \((\S+)\)\s*$")
TOP = re.compile(r"^\*\*viewing lines \[0 - \d+\] of \d+\*\*$")


class NoSearch:
    def search(self, query, topn):  # only `open` is checked here
        return []


def body(page: str) -> str:
    """The page without its cursor number."""
    return re.sub(r"^\[\d+\]", "[]", page)


def main() -> None:
    t0 = time.time()
    corpus = Corpus(sorted((config.RAW / "or_corpus" / "data").glob("*.parquet")))
    print(f"  {len(corpus):,} pages of the teacher's corpus on this machine", flush=True)
    backend = CorpusBackend(corpus, NoSearch())
    outcome, seen, examples = Counter(), set(), []
    for row in released.iter_rows((42, 43), columns=["qid", "messages"]):
        msgs = row["messages"]
        for a, t in zip(msgs, msgs[1:]):
            if a["recipient"] != "browser.open" or t["role"] != "tool":
                continue
            page = released.text_of(t)
            lines = page.split("\n", 2)
            m = HEADER.match(lines[0]) if lines else None
            if not m or len(lines) < 2 or not TOP.match(lines[1]) or m.group(2) not in corpus.id_of_url:
                continue
            url = m.group(2)
            try:
                args = json.loads(released.text_of(a))
            except json.JSONDecodeError:
                continue
            lines_asked = args.get("num_lines", -1)
            if (url, lines_asked) in seen or not isinstance(lines_asked, int):
                continue
            seen.add((url, lines_asked))
            call = {"id": url} if lines_asked == -1 else {"id": url, "num_lines": lines_asked}
            ours = Browser(backend).call("browser.open", call)
            same = body(ours) == body(page)
            outcome["same" if same else "different"] += 1
            if not same and len(examples) < 8:
                k = next((i for i, (x, y) in enumerate(zip(body(ours), body(page))) if x != y), min(len(ours), len(page)))
                examples.append({"qid": int(row["qid"]), "seed": row["seed"], "url": url, "at": k,
                                 "ours": body(ours)[max(0, k - 40):k + 60], "theirs": body(page)[max(0, k - 40):k + 60]})
    out = {"pages_on_disk": len(corpus), "pages_compared": sum(outcome.values()), **outcome, "examples": examples}
    (config.RUNS / "data" / "page_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  {sum(outcome.values()):,} opened pages compared: {dict(outcome)}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
