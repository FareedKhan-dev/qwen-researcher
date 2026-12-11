"""qrkit/browser/backend.py: the offline corpus behind gpt-oss's browser tool.

The browser asks its backend for two things: search results for a query, and the page at a URL. Our
backend answers both from a local corpus, with the same rules as the service that produced the released
trajectories (written from reading it, not copied):
- search returns up to `topn` documents (the tool always asks for 20), each with its front-matter title,
  or "Doc <docid>" when it has none, and a snippet of at most 180 characters;
- the snippet is Lucene's highlighter summary of the page for the query, cut to 180 characters
  (`lucene.py` reproduces it; the first version, `snippet_v1`, is kept for the D12 comparison);
- a page is found by its exact URL; a miss is a 404 whose text the tool shows to the model.
"""

from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from gpt_oss.tools.simple_browser.page_contents import process_html

from . import lucene

SNIPPET_CHARS = 180
ELLIPSIS = " … "
SNIPPET_IMPL = "lucene"  # or "v1", the first version, kept only to measure the difference (D12)
FALLBACKS = {"count": 0}  # highlighter failures other than a query Lucene cannot parse


class BackendError(Exception):
    """Raised for anything the browser should show as an error page."""


class Corpus:
    """Documents kept as Arrow columns, indexed by docid and by exact URL."""

    def __init__(self, paths: list[Path]):
        tables = [pq.read_table(p, columns=["docid", "url", "text"]) for p in paths]
        self.table = pa.concat_tables(tables)
        ids = [str(x) for x in self.table.column("docid").to_pylist()]
        urls = self.table.column("url").to_pylist()
        self.row_of = {d: i for i, d in enumerate(ids)}
        self.id_of_url = {u: d for d, u in zip(ids, urls) if u}
        self.url_of = dict(zip(ids, urls))

    def __len__(self) -> int:
        return self.table.num_rows

    def text(self, docid: str) -> str | None:
        row = self.row_of.get(str(docid))
        return None if row is None else self.table.column("text")[row].as_py()


# A front-matter block: '---', 'title:', optional 'author:' and 'date:', '---', then the body up to the
# next '---' or the end. Their service applied the first such block found anywhere in the text, and its
# body stops at the next '---', so a page with a horizontal rule is cut there; we keep that behaviour.
_FRONT_MATTER = re.compile(
    r"---\s*(?:title:\s*(?P<title>.+?)\s*)(?:author:\s*(?P<author>.+?)\s*)?(?:date:\s*(?P<date>.+?)\s*)?"
    r"---\s*(?P<content>.*?)(?=---|$)", re.DOTALL)


def parse_page(docid: str, raw: str) -> tuple[str, str]:
    """(title, body) of one stored document."""
    m = _FRONT_MATTER.search(raw or "")
    if m:
        return (m.group("title") or f"Doc {docid}").strip(), (m.group("content") or "").strip()
    return f"Doc {docid}", (raw or "").strip()


# ---- the snippet: our Python version of a Lucene UnifiedHighlighter summary -------------------------------

_SMART_QUOTES = dict.fromkeys(map(ord, "“”„«»「」『』"), '"')
_TOKEN = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])[\"')\]]*\s+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


def parse_query(query: str) -> tuple[list[str], list[list[str]]] | None:
    """Terms and quoted phrases of a query, or None where Lucene's parser would fail."""
    q = (query or "").translate(_SMART_QUOTES)
    if q.count('"') % 2:
        q = q.replace('"', "")  # an unpaired quote is dropped, as their service did
    if q.count("(") != q.count(")") or q.count("[") != q.count("]") or q.count("{") != q.count("}"):
        return None
    if re.search(r"(^|\s)(AND|OR|NOT|[+\-!])\s*$", q.strip()):
        return None
    phrases = [_tokens(p) for p in re.findall(r'"([^"]*)"', q)]
    rest = re.sub(r'"[^"]*"', " ", q)
    terms = [t for t in _tokens(re.sub(r"\b[\w.]+:(?=\S)", " ", rest)) if t not in ("and", "or", "not")]
    return terms, [p for p in phrases if p]


def _passages(content: str) -> list[str]:
    """Sentence-sized passages, each keeping its trailing whitespace like a Java sentence iterator."""
    out, start = [], 0
    for m in _SENTENCE_END.finditer(content):
        out.append(content[start:m.end()])
        start = m.end()
    if start < len(content):
        out.append(content[start:])
    return out


def snippet(query: str, content: str) -> str:
    """The 180-character snippet for one page."""
    if SNIPPET_IMPL == "lucene":
        return lucene.snippet(query, content, SNIPPET_CHARS)
    return snippet_v1(query, content)


def snippet_v1(query: str, content: str, max_passages: int = 50) -> str:
    """The first version: every passage holding a query term or phrase, joined with ' … '."""
    parsed = parse_query(query)
    if parsed is None:
        return content[:SNIPPET_CHARS]
    terms, phrases = set(parsed[0]), parsed[1]
    hits = []
    for p in _passages(content):
        toks = _tokens(p)
        if terms & set(toks) or any(_holds(toks, ph) for ph in phrases):
            hits.append(p)
            if len(hits) >= max_passages:
                break
    if not hits:
        return content.strip()[:SNIPPET_CHARS]
    return ELLIPSIS.join(hits).strip()[:SNIPPET_CHARS]


def _holds(tokens: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return any(tokens[i:i + n] == phrase for i in range(len(tokens) - n + 1))


# ---- the backend the browser tool calls ---------------------------------------------------------------------

class CorpusBackend:
    """search and fetch over a Corpus and any searcher with `search(query, topn) -> [(docid, score)]`."""

    source = "web"

    def __init__(self, corpus: Corpus, searcher, clock_start: int = 1768567515):
        self.corpus = corpus
        self.searcher = searcher
        self._clock = clock_start  # deterministic `web-search://ts=` values, so episodes replay exactly
        self.last_hits: list[str] = []

    def _tick(self) -> int:
        self._clock += 7
        return self._clock

    async def search(self, query: str, topn: int = 20, session=None):
        hits = self.searcher.search(query, topn)
        rows = []
        for docid, _score in hits:
            raw, url = self.corpus.text(docid), self.corpus.url_of.get(str(docid))
            if not raw or not url:
                continue
            title, body = parse_page(str(docid), raw)
            try:
                summary = snippet(query, body)
            except Exception:  # noqa: BLE001  any highlighter failure falls back, as theirs did
                FALLBACKS["count"] += 1
                summary = body[:SNIPPET_CHARS]
            rows.append((html_lib.escape(title, quote=True), html_lib.escape(url, quote=True),
                         html_lib.escape(summary, quote=True)))
        self.last_hits = [str(d) for d, _ in hits]
        if not rows:
            raise BackendError(f"No results returned for any query: {[query]}")
        items = "".join(f"<li><a href='{u}'>{t}</a> {s}</li>" for t, u, s in rows)
        page = f"\n<html><body>\n<h1>Search Results</h1>\n<ul>\n{items}\n</ul>\n</body></html>\n"
        return process_html(html=page, url=f"web-search://ts={self._tick()}", title=query, display_urls=True,
                            session=session)

    async def fetch(self, url: str, session=None):
        if url.startswith("view-source:"):
            url = url[len("view-source:"):]
        docid = self.corpus.id_of_url.get(url)
        if docid is None:
            raise BackendError(f'Search error 404: {{"detail":"URL not found in corpus: {url}"}}')
        raw = self.corpus.text(docid)
        if not raw:
            raise BackendError(f'Search error 404: {{"detail":"Content not found for docid: {docid} (URL: {url})"}}')
        title, body = parse_page(docid, raw)
        return process_html(html=body, url=url, title=title, display_urls=True, session=session)


class Bm25Searcher:
    """BM25 over a Corpus (the laptop's mini corpus for the teacher demo and the rehearsals)."""

    def __init__(self, corpus: Corpus, cache_dir: Path | None = None):
        import bm25s

        self.corpus = corpus
        self.ids = [str(x) for x in corpus.table.column("docid").to_pylist()]
        if cache_dir is not None and (cache_dir / "params.index.json").exists():
            self.index = bm25s.BM25.load(str(cache_dir))
        else:
            texts = corpus.table.column("text").to_pylist()
            self.index = bm25s.BM25()
            self.index.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                self.index.save(str(cache_dir))

    def search(self, query: str, topn: int) -> list[tuple[str, float]]:
        import bm25s

        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        if not tokens.vocab:
            return []
        docs, scores = self.index.retrieve(tokens, k=min(topn, len(self.ids)), show_progress=False)
        return [(self.ids[int(d)], float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]
