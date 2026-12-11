"""scripts/first_sight.py: could a reader have known which result to open? (D31, exploratory)

  first_sight.py [--dry | --cached]

For each model and each test question, the moment is the first search whose first screen showed a gold page. The
screen is taken from the run's token record exactly as the model saw it. Qwen3.8-27B gets the question and that
screen, nothing else, and names the one result it would open. Its choice is compared with what the model itself
did next, and with what OpenResearcher-30B did at the same point of its own published sessions. Stage "first_sight",
one request per moment. The requests hold benchmark text and stay in the git-ignored cache; the output file holds
ids, places and kinds only. --dry counts the moments and asks nobody.
A request that is still thinking after 15 minutes counts as "no reply" and is not repeated. --cached sends nothing:
it rebuilds the file from the stored replies, and a moment without one is a "no reply".
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qrkit import agent, bcplus, clients, config  # noqa: E402
from qrkit.browser.backend import Corpus  # noqa: E402
from their_log_stats import LOGS, marks_of, opened_url, page_items  # noqa: E402

EVAL = config.RUNS / "vm" / "phase_c" / "runs_eval"
ITEMS = config.RUNS / "bcplus" / "eval_items.jsonl"
OUT = config.RUNS / "data" / "first_sight.json"
CHOICE = re.compile(r"link:\s*\**\s*(\d+|none)", re.I)
ASK = """A researcher works on the question below and has just run one search. You see the first screen of results as the browser shows it. Each result has a link number, a title and a short preview.

[question]
{question}

[results]
{page}

Which single result should be opened next to get closer to the answer? End your reply with one line that holds only "link: " and its number. If no result is worth opening, end with "link: none"."""


def next_move(log: list[dict], i: int, gold: set[str], evidence: set[str]) -> str:
    """What the model did right after search number i of its log."""
    if i + 1 >= len(log):
        return "ended"
    c = log[i + 1]
    if "hits" in c:
        return "searched again"
    if c["name"].endswith("open"):
        return kind_of(c.get("opened"), gold, evidence) if c.get("opened") else "no page came up"
    return "searched in the page"


def kind_of(doc: str | None, gold: set[str], evidence: set[str]) -> str:
    return "gold page" if doc in gold else "other evidence" if doc in evidence else "another page"


def moments(system: str) -> list[dict]:
    """One entry per question on which a gold page was ever on a results screen."""
    out = []
    for r in (json.loads(x) for x in (EVAL / f"{system}_test" / "results.jsonl").read_text(encoding="utf-8").splitlines()):
        q, log = r["query_id"], r["calls_log"]
        docs = bcplus.doc_ids(q)
        gold, evidence = set(docs["gold"]), set(docs["evidence"])
        pages = agent.pages_shown(np.load(EVAL / f"{system}_test" / "tokens" / f"{q}.npy"))
        for i, (c, page) in enumerate(zip(log, pages, strict=True)):
            if "hits" not in c:
                continue
            shown = agent.on_screen(page, c["hits"])
            if gold & set(shown.values()):
                out.append({"system": system, "query_id": q, "search": sum("hits" in x for x in log[:i + 1]), "page": page, "shown": shown,
                            "gold_links": [k for k, d in shown.items() if d in gold], "own": next_move(log, i, gold, evidence),
                            "gold": gold, "evidence": evidence})
                break
    return out


def reference_moves(ids: list[str]) -> list[dict]:
    """The same moment in OpenResearcher-30B's published sessions: what it did right after first seeing a gold page."""
    corpus = Corpus(sorted((config.RAW / "bcplus_corpus" / "data").glob("*.parquet")))
    docs = {q: {k: set(v) for k, v in bcplus.doc_ids(q).items()} for q in ids}
    marks = marks_of(corpus, set().union(*[d["gold"] for d in docs.values()]))
    out = []
    for shard in sorted(LOGS.glob("node_0_shard_*.jsonl")):
        for line in shard.open(encoding="utf-8"):
            d = json.loads(line) if line.strip() else {"qid": None}
            q = str(d["qid"])
            if q not in docs:
                continue
            gold, evidence, steps = docs[q]["gold"], docs[q]["evidence"], []
            for m, after in zip(d["messages"], d["messages"][1:] + [{"role": ""}]):
                if m["role"] == "assistant" and m.get("tool_calls"):
                    steps.append((m["tool_calls"][0]["function"]["name"].split(".")[-1], (after.get("content") or "") if after["role"] == "tool" else ""))
            gold_marks = {marks[x] for x in gold if x in marks}
            for i, (name, page) in enumerate(steps):
                places = [k for k, it in enumerate(page_items(page)) if (it["title"], it["domain"]) in gold_marks] if name == "search" and "Search Results" in page else []
                if places:
                    nxt, shown = steps[i + 1] if i + 1 < len(steps) else ("", "")
                    doc = corpus.id_of_url.get(opened_url(shown) or "") if nxt == "open" else None
                    own = {"": "ended", "search": "searched again", "find": "searched in the page"}.get(nxt) or (kind_of(doc, gold, evidence) if doc else "no page came up")
                    out.append({"system": "reference", "query_id": q, "gold_links": places, "own": own})
                    break
    return out


def choice(text: str) -> int | None:
    """The link number in the last "link:" line; None for "none" and for a reply without such a line."""
    got = CHOICE.findall(text or "")
    return int(got[-1]) if got and got[-1].isdigit() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--cached", action="store_true")
    a = ap.parse_args()
    clients.set_cache_only(a.cached)
    work = moments("base") + moments("trained")
    for s in ("base", "trained"):
        mine = [m for m in work if m["system"] == s]
        print(f"  {s:<8} {len(mine)} moments; first gold place, median {np.median([m['gold_links'][0] + 1 for m in mine]):g}; results on the screen, median {np.median([len(m['shown']) for m in mine]):g}; its own next move: {dict(Counter(m['own'] for m in mine))}")
    big = reference_moves(bcplus.splits()["test"][:len({json.loads(x)["query_id"] for x in (EVAL / "base_test" / "launched.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()})])
    print(f"  30B model {len(big)} moments; first gold place, median {np.median([m['gold_links'][0] + 1 for m in big]):g}; its own next move: {dict(Counter(m['own'] for m in big))}")
    if a.dry:
        return
    question = {x["query_id"]: x["question"] for x in (json.loads(y) for y in ITEMS.read_text(encoding="utf-8").splitlines() if y.strip())}
    client = clients.QwenClient(clients.Store())

    def ask(m: dict) -> dict:
        try:
            rep = client.chat(config.Q27B, [{"role": "user", "content": ASK.format(question=question[m["query_id"]], page=m["page"])}],
                              role="first_sight", run="first_sight", thinking=True, max_tokens=8192, temperature=0.0, max_attempts=1)
            text = rep.text if rep.ok else None
        except clients.CacheMiss:
            text = None
        k = choice(text)
        doc = m["shown"].get(k)
        picked = "no reply" if text is None else "none" if k is None else kind_of(doc, m["gold"], m["evidence"]) if doc else "a link that is not there"
        return {x: m[x] for x in ("system", "query_id", "search", "gold_links", "own")} | {"on_screen": len(m["shown"]), "link": k, "picked": picked}

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(ask, work))
    OUT.write_text(json.dumps({"model": "Qwen3.8-27B", "rows": rows, "reference": big}, indent=1), encoding="utf-8")
    for s in ("base", "trained"):
        mine = [r for r in rows if r["system"] == s]
        print(f"  Qwen3.8-27B on the {s} model's screens: {dict(Counter(r['picked'] for r in mine))}; the first result is a gold page on {sum(r['gold_links'][0] == 0 for r in mine)} of {len(mine)}")
    print(f"  spent on this stage: {client.store.spent('qwen', 'first_sight'):.1f} credits; wrote {OUT}")


if __name__ == "__main__":
    main()
