"""qrkit/browser/validate.py: check our search pages against the ones OpenResearcher-30B saw on BrowseComp-Plus.

Their evaluation logs hold every search the model made and the page it got back, with Lucene snippets.
For each logged page we find the BC+ documents it listed (by title and domain), rebuild the page with our
backend from the same documents in the same order, and compare the result lines. Only match rates leave
this module: the logged queries are written from BC+ questions and are never printed.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from .backend import CorpusBackend, parse_page
from .render import Browser

LOGS = Path(__file__).resolve().parents[2] / "data" / "raw" / "or_evallogs" / "browsecomp_plus" / "OpenResearcher_30B_A3B"
_LINE = re.compile(r"^L(\d+): ?(.*)$")
_MARK = re.compile(r" *\* 【(\d+)†(.*?)†([^】]*)】 ?")


def page_lines(text: str) -> list[str]:
    """The numbered lines of a rendered page, without their `Lk: ` prefixes."""
    out = []
    for raw in (text or "").split("\n"):
        m = _LINE.match(raw)
        if m:
            out.append(m.group(2))
    return out


def page_items(text: str) -> list[dict]:
    """Search results of a rendered page: link id, title, domain and snippet.

    gpt-oss wraps long lines at a space and keeps the space, so the page's lines join directly into one
    string. A long title can wrap inside its own `【id†title†domain】` marker, so results are split on
    the markers in the joined text, never line by line.
    """
    joined = "".join(page_lines(text))
    marks = list(_MARK.finditer(joined))
    items = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(joined)
        items.append({"id": int(m.group(1)), "title": m.group(2), "domain": m.group(3),
                      "snippet": joined[m.end():end]})
    return items


def logged_searches(limit: int | None = None) -> list[tuple[str, str]]:
    """(query, rendered page) of every logged search that returned a results page."""
    out = []
    for shard in sorted(LOGS.glob("node_0_shard_*.jsonl")):
        for line in shard.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            msgs = json.loads(line)["messages"]
            for a, t in zip(msgs, msgs[1:]):
                calls = a.get("tool_calls") or []
                if a.get("role") != "assistant" or not calls or t.get("role") != "tool":
                    continue
                fn = calls[0].get("function") or {}
                if fn.get("name") != "browser.search":
                    continue
                args = fn.get("arguments")
                args = json.loads(args) if isinstance(args, str) else (args or {})
                if "query" in args and "Search Results" in (t.get("content") or ""):
                    out.append((str(args["query"]), t["content"]))
                    if limit and len(out) >= limit:
                        return out
    return out


class FixedSearcher:
    """Returns the docids it is given, so a logged page can be rebuilt from the same documents."""

    def __init__(self):
        self.docids: list[str] = []

    def search(self, query: str, topn: int) -> list[tuple[str, float]]:
        return [(d, 1.0) for d in self.docids[:topn]]


def title_index(corpus) -> dict:
    """(title, domain) -> docids, from every document's front matter."""
    from gpt_oss.tools.simple_browser.page_contents import get_domain

    index = defaultdict(list)
    for docid in corpus.row_of:
        title, _ = parse_page(docid, corpus.text(docid) or "")
        index[(title, get_domain(corpus.url_of.get(docid) or ""))].append(docid)
    return index


def validate_snippets(corpus, searches: list[tuple[str, str]], index: dict) -> dict:
    """Rebuild logged pages from the same documents; count equal snippets and equal pages."""
    fixed = FixedSearcher()
    backend = CorpusBackend(corpus, fixed)
    items_total = items_equal = pages = pages_equal = skipped = 0
    for query, logged in searches:
        theirs = page_items(logged)
        docids = []
        for it in theirs:
            hit = index.get((it["title"], it["domain"]), [])
            if len(hit) != 1:
                break
            docids.append(hit[0])
        if not theirs or len(docids) != len(theirs):
            skipped += 1
            continue
        fixed.docids = docids
        ours = page_items(Browser(backend).call("browser.search", {"query": query}))
        pages += 1
        view = re.search(r"viewing lines \[(\d+) - (\d+)\] of (\d+)", logged)
        if view and int(view.group(2)) < int(view.group(3)):
            theirs, ours = theirs[:-1], ours[:len(theirs) - 1]  # the view cut the last item mid-snippet
        same = [a["snippet"] == b["snippet"] for a, b in zip(ours, theirs)]
        items_total += len(theirs)
        items_equal += sum(same)
        pages_equal += len(ours) == len(theirs) and all(same)
    return {"pages_compared": pages, "pages_skipped": skipped, "items": items_total,
            "items_equal": items_equal, "pages_equal": pages_equal}


# ---- the cached cases (scripts/snippet_cases.py) and a fast, parallel score ------------------------------

CASES = Path(__file__).resolve().parents[2] / "runs" / "data" / "snippet_cases.jsonl"
DOCS = Path(__file__).resolve().parents[2] / "runs" / "data" / "snippet_docs.parquet"
_W: dict = {}


def load_cases(path: Path = CASES) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _init_worker(rules: dict, docs: str, impl: str) -> None:
    from . import backend, lucene
    lucene.SENTENCE_RULES.update(rules)
    backend.SNIPPET_IMPL = impl
    corpus = backend.Corpus([Path(docs)])
    fixed = FixedSearcher()
    _W.update(corpus=corpus, fixed=fixed, browser=Browser(CorpusBackend(corpus, fixed)))


def _path(query: str, body: str) -> str:
    """Which way the snippet was made: a query Lucene cannot parse, a page with no match, or highlights."""
    from . import lucene
    try:
        tree = lucene.parse_query(lucene.drop_unpaired_quotes(query))
    except lucene.QueryParseError:
        return "parse_error"
    return "highlighted" if lucene._Page(lucene.tokenize(body)).matches(tree) else "no_match"


def _score_case(case: dict) -> dict:
    from . import backend
    out = defaultdict(lambda: [0, 0])
    before = backend.FALLBACKS["count"]
    theirs = page_items(case["logged"])
    _W["fixed"].docids = case["docids"]
    ours = page_items(_W["browser"].call("browser.search", {"query": case["query"]}))
    view = re.search(r"viewing lines \[(\d+) - (\d+)\] of (\d+)", case["logged"])
    if view and int(view.group(2)) < int(view.group(3)):
        theirs = theirs[:-1]  # the view cut the last item mid-snippet
    for k, it in enumerate(theirs):
        _title, body = parse_page(case["docids"][k], _W["corpus"].text(case["docids"][k]) or "")
        same = k < len(ours) and ours[k]["snippet"] == it["snippet"]
        cell = out[_path(case["query"], body)]
        cell[0] += 1
        cell[1] += same
    out["fallbacks"] = [backend.FALLBACKS["count"] - before, 0]
    return {k: tuple(v) for k, v in out.items()}


def score_cases(cases: list[dict], rules: dict | None = None, impl: str = "lucene", workers: int = 8,
                docs: Path = DOCS) -> dict:
    """Equal snippets by path, over the cached cases, with the given implementation and sentence rules."""
    import multiprocessing as mp
    rules = rules or {}
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(rules, str(docs), impl)) as pool:
        parts = pool.map(_score_case, cases, chunksize=8)
    total = defaultdict(lambda: [0, 0])
    fallbacks = 0
    for part in parts:
        for k, (n, eq) in part.items():
            if k == "fallbacks":
                fallbacks += n
                continue
            total[k][0] += n
            total[k][1] += eq
    items = sum(v[0] for v in total.values())
    equal = sum(v[1] for v in total.values())
    return {"impl": impl, "rules": rules, "items": items, "equal": equal, "rate": round(equal / max(1, items), 4),
            "fallbacks": fallbacks,
            "by_path": {k: {"items": v[0], "equal": v[1], "rate": round(v[1] / max(1, v[0]), 4)}
                        for k, v in sorted(total.items())}}
