"""scripts/their_log_stats.py: what OpenResearcher-30B did on BrowseComp-Plus, measured from its published log.

One row per question, ids and measurements only (the canary rule): GPT-4.1's verdict, tool calls, turns, the
gold and evidence pages it opened and the ones its searches surfaced, the turn of the first gold open, and
the stated confidence. Opened pages are matched to documents by their exact URL. Search results show a title
and a domain, so a result counts as a gold page when a gold page has that title and domain.

    .venv/Scripts/python.exe scripts/their_log_stats.py     ->  runs/data/their_bcplus.parquet
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from qrkit import answers, bcplus, config  # noqa: E402
from qrkit.browser.backend import Corpus, parse_page  # noqa: E402
from qrkit.browser.validate import LOGS, page_items  # noqa: E402

OUT = config.RUNS / "data" / "their_bcplus.parquet"
_HEADER = re.compile(r"^\[(\d+)\] (.*) \((\S+)\)\s*$")


def opened_url(page: str) -> str | None:
    """The URL in an opened page's first line, `[cursor] title (url)`; None for search pages and errors."""
    m = _HEADER.match((page or "").split("\n", 1)[0])
    if not m or m.group(3).startswith("web-search://"):
        return None
    return m.group(3)


def marks_of(corpus: Corpus, docids: set[str]) -> dict[str, tuple[str, str]]:
    """(title, domain) of each listed document, as a search page would show it."""
    from gpt_oss.tools.simple_browser.page_contents import get_domain

    out = {}
    for d in docids:
        raw = corpus.text(d)
        if raw is not None:
            out[d] = (parse_page(d, raw)[0], get_domain(corpus.url_of.get(d) or ""))
    return out


def main() -> None:
    t0 = time.time()
    corpus = Corpus(sorted((config.RAW / "bcplus_corpus" / "data").glob("*.parquet")))
    want = {r["query_id"]: {"gold": {d["docid"] for d in r["gold"]}, "evidence": {d["docid"] for d in r["evidence"]}}
            for r in bcplus.load()}
    marks = marks_of(corpus, set().union(*[v["gold"] | v["evidence"] for v in want.values()]))
    verdicts = {str(r["qid"]): r for r in (json.loads(x) for x in (LOGS / "evaluated.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip())}
    rows = []
    for shard in sorted(LOGS.glob("node_0_shard_*.jsonl")):
        for line in shard.open(encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            qid = str(d["qid"])
            gold, evid = want[qid]["gold"], want[qid]["evidence"]
            gold_marks = {marks[x] for x in gold if x in marks}
            evid_marks = {marks[x] for x in evid if x in marks}
            n = {"search": 0, "open": 0, "find": 0}
            opened, gold_opened, evid_opened = [], set(), set()
            searched_gold = searched_evid = False
            first_gold_turn, turn, empty = None, 0, 0
            msgs = d["messages"]
            for i, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                turn += 1
                calls = m.get("tool_calls") or []
                if not calls:
                    empty += not (m.get("content") or "").strip()
                    continue
                name = (calls[0].get("function") or {}).get("name", "").split(".")[-1]
                n[name] = n.get(name, 0) + 1
                page = msgs[i + 1].get("content") or "" if i + 1 < len(msgs) and msgs[i + 1]["role"] == "tool" else ""
                if name == "search" and "Search Results" in page:
                    seen = {(it["title"], it["domain"]) for it in page_items(page)}
                    searched_gold |= bool(seen & gold_marks)
                    searched_evid |= bool(seen & evid_marks)
                elif name == "open":
                    doc = corpus.id_of_url.get(opened_url(page) or "")
                    if doc:
                        opened.append(doc)
                        if doc in gold:
                            gold_opened.add(doc)
                            first_gold_turn = first_gold_turn or turn
                        if doc in evid:
                            evid_opened.add(doc)
            v = verdicts.get(qid, {})
            rows.append({"query_id": qid, "correct": v.get("correct"), "status": d.get("status"), "turns": turn,
                         "search": n["search"], "open": n["open"], "find": n["find"],
                         "calls": n["search"] + n["open"] + n["find"], "empty_turns": empty,
                         "pages_opened": len(opened), "different_pages": len(set(opened)), "gold_opened": len(gold_opened),
                         "evidence_opened": len(evid_opened),
                         "gold_searched": searched_gold, "evidence_searched": searched_evid,
                         "first_gold_turn": first_gold_turn, "seconds": d.get("latency_s"),
                         "confidence": answers.parse_confidence(v.get("gen_output") or "")})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    ok = df.correct == True  # noqa: E712  None means no verdict and counts as not correct
    print(f"  {len(df)} questions, {int(ok.sum())} correct ({ok.mean():.2%}), {time.time() - t0:.0f} s")
    for name, hit in (("gold opened", df.gold_opened > 0), ("gold in a search page", df.gold_searched),
                      ("evidence opened", df.evidence_opened > 0), ("evidence in a search page", df.evidence_searched)):
        print(f"  {name:<28} on {hit.mean():6.1%} of questions   P(correct | it) {ok[hit].mean():6.1%}   "
              f"P(it | correct) {hit[ok].mean():6.1%}   P(correct | not) {ok[~hit].mean():6.1%}  n {int((~hit).sum())}")


if __name__ == "__main__":
    main()
