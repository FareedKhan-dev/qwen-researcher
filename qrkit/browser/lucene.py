"""qrkit/browser/lucene.py: our Python version of the Lucene path behind their search snippets.

Their search service built every snippet with Lucene, as one call:
1. the classic QueryParser, over a StandardAnalyzer, turns the query into clauses (a trailing `?` makes
   a wildcard, `+`, `-`, AND and NOT change which pages match, and a parse error falls back to the page
   start);
2. a UnifiedHighlighter built without a searcher finds every match in the page, grows each match to its
   whole Java sentence, scores those sentences, keeps the best 50 and puts them back in page order;
3. the passage formatter joins the kept sentences, writing " … " only between sentences that are not
   adjacent; the service strips the result and keeps the first 180 characters.

This module reproduces that path in plain Python, written from Lucene's documented behaviour (nothing
copied). How closely it matches their logged snippets is measured in `validate.py` and recorded as D12.
"""

from __future__ import annotations

import bisect
import heapq
import re
from dataclasses import dataclass, field

import numpy as np
import regex as rx

ELLIPSIS = " … "
MAX_PASSAGES = 50
MAX_TOKEN_CHARS = 255

# switches for the sentence rules, measured against the logged snippets (see D12)
SENTENCE_RULES = {"rules": "jdk", "first_passage_quirk": True, "weight_by_doc_freq": False,
                  "newline_breaks": False, "digit_starts": False, "any_after_period": False}


class QueryParseError(Exception):
    """Where Lucene's classic QueryParser throws, so the service fell back to the page start."""


# ---- 1. StandardTokenizer + LowerCaseFilter: words by the Unicode word-break rules -----------------------

_MIDLETTER = ":\u00b7\u0387\u05f4\u2027\ufe13\ufe55\uff1a"
_MIDNUMLETQ = ".\u2018\u2019\u2024\ufe52\uff07\uff0e'"
_MIDNUM = ",;\u037e\u0589\u060c\u060d\u066c\u07f8\u2044\ufe10\ufe14\ufe50\ufe54\uff0c\uff1b"
_CJK = r"\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\u30fc"
_LET = rf"[\p{{Alphabetic}}--[{_CJK}\p{{M}}]]"
_W = rf"[\p{{Alphabetic}}\p{{Nd}}\p{{M}}\p{{Pc}}\u202f--[{_CJK}]]"
_JOIN = (rf"(?:(?<={_LET}\p{{M}}*)[{_MIDLETTER}{_MIDNUMLETQ}](?={_LET})"
         rf"|(?<=\p{{Nd}}\p{{M}}*)[{_MIDNUM}{_MIDNUMLETQ}](?=\p{{Nd}}))")
_TOKEN = rx.compile(rf"(?P<w>{_W}+(?:{_JOIN}{_W}+)*)|(?P<h>[\p{{Script=Han}}\p{{Script=Hiragana}}])"
                    rf"|(?P<k>[\p{{Script=Katakana}}\u30fc\p{{Pc}}]+)", rx.V1)
_HAS_WORD = rx.compile(r"[\p{Alphabetic}\p{Nd}]", rx.V1)
_ASTRAL = re.compile("[\U00010000-\U0010ffff]")


def _lower(tok: str) -> str:
    """Lowercase one code point at a time, as Java's Character.toLowerCase does."""
    if "İ" not in tok and "Σ" not in tok:
        return tok.lower()
    return "".join("i" if c == "İ" else c.lower()[0] for c in tok)


@dataclass
class Token:
    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """StandardAnalyzer tokens: Unicode words, each Han or Hiragana character alone, lowercased."""
    out = []
    for m in _TOKEN.finditer(text or ""):
        s, e = m.span()
        if m.lastgroup == "w" and not _HAS_WORD.search(m.group()):
            continue  # underscores or marks alone are not words
        if m.lastgroup == "k" and not rx.search(r"[\p{Script=Katakana}\u30fc]", m.group()):
            continue
        for a in range(s, e, MAX_TOKEN_CHARS):  # long words are cut into pieces, not dropped
            b = min(e, a + MAX_TOKEN_CHARS)
            out.append(Token(_lower(text[a:b]), a, b))
    return out


# ---- 2. Java's sentence BreakIterator (java.text, Locale.ROOT) -----------------------------------------
#
# The forward rules follow OpenJDK's SentenceBreakRules (read, not copied): a sentence ends after `!` or
# `?` (and any closing punctuation and spaces), and after a period only when what follows the spaces is a
# capital letter, or a run of opening punctuation or symbols that ends in a letter. A newline is plain
# whitespace. Java finds the first boundary before an offset by scanning backward to a "safe" point first
# (a period or terminator followed by a symbol, a digit or a lower-case letter), and Lucene asks with an
# empty cache only for a page's first passage, so that passage can start at such a point (D12).

_SPACE = r"[\t\r\f\n \p{Zs}]"
_END = r"[\p{Pe}\p{Pf}\"']"
_START = r"[\p{Ps}\p{Pi}\"']"
_IGN = r"[\p{Mn}\p{Me}\p{Cf}]"
_TERMS = r"!?。！？"
_PERIODS = r".．"
_SENT_START = (r"[^\p{L}\t\r\f\n \p{Zs}\p{Ps}\p{Pi}\p{Pe}\p{Pf}\"'\p{N}!?。！？.．,"
               r" \p{Mn}\p{Me}\p{Cf}]")


def _guess_breaker(newline_breaks: bool, digit_starts: bool, any_after_period: bool):
    """The first version, before the JDK rules were read; kept only to measure the difference (D12)."""
    space = r"[\t\r\f \p{Zs}]" if newline_breaks else _SPACE
    excluded = r"\p{Ll}\t\r\f\n \p{Zs}\p{Ps}\p{Pi}\p{Pe}\p{Pf}\"'!?。！？.． \p{Mn}\p{Me}\p{Cf}"
    if not digit_starts:
        excluded += r"\p{N}"
    sent_start = rf"[^{excluded}]"
    after = "" if any_after_period else rf"(?={_START}*{sent_start})"
    rules = [rf"[{_TERMS}](?:[{_TERMS}{_PERIODS}]|{_END}|{_IGN})*{space}*",
             rf"[{_PERIODS}](?:[{_PERIODS}]|{_END}|{_IGN})*{space}+{after}",
             r" "]
    if newline_breaks:
        rules.append(r"\r?\n")
    return rx.compile("|".join(f"(?:{r})" for r in rules), rx.V1)


def _jdk_breaker():
    rules = [r" ",
             r"[।॥]" + _SPACE + "*",
             rf"[{_PERIODS}](?:[{_PERIODS}]|{_END})*{_SPACE}+(?=[\p{{L}}--\p{{Ll}}])",
             rf"[{_PERIODS}](?:[{_PERIODS}]|{_END})*{_SPACE}*(?=(?:{_START}|{_SENT_START})+\p{{L}})",
             rf"[{_TERMS}](?:[{_TERMS}{_PERIODS}]|{_END})*{_SPACE}* ?"]
    return rx.compile("|".join(f"(?:{r})" for r in rules), rx.V1)


# the backward "safe points": a period or a terminator, closing punctuation, spaces, opening punctuation,
# then a symbol (after a period) or a symbol, lower-case letter or digit (after a terminator)
_SAFE_POINT = rx.compile(rf"[{_PERIODS}]{_END}*{_SPACE}*{_START}*{_SENT_START}"
                         rf"|[{_TERMS}]{_END}*{_SPACE}*{_START}*(?:{_SENT_START}|\p{{Ll}}|\p{{N}})", rx.V1)

_BREAKERS: dict[tuple, object] = {}


def _breaker():
    if SENTENCE_RULES.get("rules", "jdk") == "jdk":
        key = ("jdk",)
        if key not in _BREAKERS:
            _BREAKERS[key] = _jdk_breaker()
    else:
        key = ("guess", SENTENCE_RULES["newline_breaks"], SENTENCE_RULES["digit_starts"],
               SENTENCE_RULES["any_after_period"])
        if key not in _BREAKERS:
            _BREAKERS[key] = _guess_breaker(*key[1:])
    return _BREAKERS[key]


def sentence_bounds(text: str) -> list[int]:
    """Every sentence boundary of `text` by forward iteration, 0 and len(text) included."""
    n = len(text)
    inner = [m.end() for m in _breaker().finditer(text) if 0 < m.end() < n]
    return [0] + sorted(set(inner)) + [n] if n else [0]


def safe_point(text: str, offset: int) -> int:
    """Where Java's backward scan from `offset` turns around: the start of the last safe point that ends
    before `offset`, or just after the last paragraph separator, or 0."""
    best = 0
    for m in _SAFE_POINT.finditer(text, 0, offset, overlapped=True):
        best = max(best, m.start())
    ps = text.rfind(" ", 0, offset)
    return max(best, ps + 1 if ps >= 0 else 0)


# ---- 3. the classic QueryParser (default operator OR, no leading wildcards) ----------------------------

_WS = " \t\n\r\u3000"
_ESC = r"\\[\s\S]"
_TSC = rf"(?:{_ESC}|[^ \t\n\r\u3000+\-!():^\[\]\"{{}}~*?\\/])"
_TC = rf"(?:{_TSC}|{_ESC}|[-+])"
# (kind, pattern) in Lucene's declaration order: the longest match wins and ties go to the earlier kind
_DEFAULT_TOKENS = [
    ("AND", r"AND|&&"), ("OR", r"OR|\|\|"), ("NOT", r"NOT|!"), ("PLUS", r"\+"), ("MINUS", r"-"),
    ("BAREOPER", r"[+\-!][ \t\n\r\u3000]"), ("LPAREN", r"\("), ("RPAREN", r"\)"), ("COLON", r":"),
    ("STAR", r"\*"), ("CARAT", r"\^"), ("QUOTED", r'"(?:[^"\\]|\\[\s\S])*"'), ("TERM", rf"{_TSC}{_TC}*"),
    ("FUZZY_SLOP", rf"~{_TC}*"), ("PREFIXTERM", rf"\*|{_TSC}{_TC}*\*"),
    ("WILDTERM", rf"(?:{_TSC}|[*?])(?:{_TC}|[*?])*"), ("REGEXPTERM", r"/(?:\\/|[^/])*/"),
    ("RANGEIN_START", r"\["), ("RANGEEX_START", r"\{"),
]
_RANGE_TOKENS = [("RANGE_TO", r"TO"), ("RANGEIN_END", r"\]"), ("RANGEEX_END", r"\}"),
                 ("RANGE_QUOTED", r'"(?:\\"|[^"])+"'), ("RANGE_GOOP", r'[^ \]}\t\n\r\u3000]+')]
_COMPILED = {k: re.compile(p) for k, p in _DEFAULT_TOKENS + _RANGE_TOKENS}
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class Tok:
    kind: str
    image: str


def lex(q: str) -> list[Tok]:
    """JavaCC-style tokens: at each point the longest match, ties to the earlier-declared kind."""
    toks, i, state, n = [], 0, "DEFAULT", len(q)
    while i < n:
        if state in ("DEFAULT", "RANGE") and q[i] in _WS:
            i += 1
            continue
        if state == "BOOST":
            m = _NUMBER.match(q, i)
            if not m:
                raise QueryParseError("a boost needs a number")
            toks.append(Tok("NUMBER", m.group()))
            i, state = m.end(), "DEFAULT"
            continue
        best = None
        for kind, _ in (_RANGE_TOKENS if state == "RANGE" else _DEFAULT_TOKENS):
            m = _COMPILED[kind].match(q, i)
            if m and m.end() > i and (best is None or m.end() > best[1]):
                best = (kind, m.end())
        if best is None:
            raise QueryParseError(f"lexical error at {i}")
        kind, end = best
        toks.append(Tok(kind, q[i:end]))
        i = end
        if kind == "CARAT":
            state = "BOOST"
        elif kind in ("RANGEIN_START", "RANGEEX_START"):
            state = "RANGE"
        elif kind in ("RANGEIN_END", "RANGEEX_END"):
            state = "DEFAULT"
    if state == "BOOST":
        raise QueryParseError("a boost needs a number")
    toks.append(Tok("EOF", ""))
    return toks


def _unescape(s: str) -> str:
    return re.sub(r"\\([\s\S])", r"\1", s)


# query nodes: ("term", field, text) ("phrase", field, terms, slop) ("multi", field, kind, value)
#              ("bool", [(occur, node)]) ("all",)
_FIRST = {"PLUS", "MINUS", "NOT", "TERM", "STAR", "LPAREN", "PREFIXTERM", "WILDTERM", "REGEXPTERM",
          "BAREOPER", "RANGEIN_START", "RANGEEX_START", "QUOTED"}


def _field_query(field: str, text: str, quoted: bool, slop: int = 0):
    terms = [t.text for t in tokenize(text)]
    if not terms:
        return None
    if len(terms) == 1:
        return ("term", field, terms[0])
    if quoted:
        return ("phrase", field, terms, slop)
    return ("bool", [("SHOULD", ("term", field, t)) for t in terms])


def _normalize(s: str) -> str:
    return _lower(s)


class _Parser:
    def __init__(self, toks: list[Tok]):
        self.toks, self.i = toks, 0

    def peek(self, k: int = 0) -> Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def take(self, kind: str | None = None) -> Tok:
        t = self.peek()
        if kind and t.kind != kind:
            raise QueryParseError(f"expected {kind}, found {t.kind}")
        self.i += 1
        return t

    def top(self, field: str = "content"):
        q = self.query(field)
        self.take("EOF")
        return q if q is not None else ("bool", [])

    def query(self, field: str):
        clauses: list[tuple[str, object]] = []
        if self.peek().kind not in _FIRST:
            raise QueryParseError(f"a query cannot start with {self.peek().kind}")
        mods = self.modifiers()
        q = self.clause(field)
        self.add(clauses, None, mods, q)
        first = q if mods is None else None
        while self.peek().kind in _FIRST | {"AND", "OR"}:
            conj = self.take().kind if self.peek().kind in ("AND", "OR") else None
            mods = self.modifiers()
            self.add(clauses, conj, mods, self.clause(field))
        if len(clauses) == 1 and first is not None:
            return first
        return ("bool", clauses) if clauses else None

    def modifiers(self) -> str | None:
        if self.peek().kind == "PLUS":
            self.take()
            return "REQ"
        if self.peek().kind in ("MINUS", "NOT"):
            self.take()
            return "NOT"
        return None

    @staticmethod
    def add(clauses: list, conj: str | None, mods: str | None, q) -> None:
        if clauses and conj == "AND" and clauses[-1][0] != "MUST_NOT":
            clauses[-1] = ("MUST", clauses[-1][1])
        if q is None:
            return
        prohibited = mods == "NOT"
        required = mods == "REQ" or (conj == "AND" and not prohibited)
        clauses.append(("MUST" if required else "MUST_NOT" if prohibited else "SHOULD", q))

    def clause(self, field: str):
        if self.peek().kind == "TERM" and self.peek(1).kind == "COLON":
            field = _unescape(self.take().image)
            self.take("COLON")
        elif self.peek().kind == "STAR" and self.peek(1).kind == "COLON":
            self.take()
            self.take("COLON")
            field = "*"
        if self.peek().kind == "LPAREN":
            self.take()
            q = self.query(field)
            self.take("RPAREN")
            if self.peek().kind == "CARAT":
                self.take()
                self.take("NUMBER")
            return q
        return self.term(field)

    def term(self, field: str):
        t = self.peek()
        if t.kind in ("TERM", "STAR", "PREFIXTERM", "WILDTERM", "REGEXPTERM", "BAREOPER"):
            self.take()
            slop = self.take().image if self.peek().kind == "FUZZY_SLOP" else None
            if self.peek().kind == "CARAT":
                self.take()
                self.take("NUMBER")
                if self.peek().kind == "FUZZY_SLOP":
                    slop = self.take().image
            return self.bare(field, t, slop)
        if t.kind in ("RANGEIN_START", "RANGEEX_START"):
            self.take()
            lo = self.take().image
            if self.peek().kind != "RANGE_TO":
                raise QueryParseError("a range needs TO")
            self.take()
            hi = self.take().image
            end = self.take()
            if end.kind not in ("RANGEIN_END", "RANGEEX_END"):
                raise QueryParseError("a range needs a closing bracket")
            if self.peek().kind == "CARAT":
                self.take()
                self.take("NUMBER")
            unq = [None if v == "*" else _normalize(v.strip('"')) for v in (lo, hi)]
            return ("multi", field, "range", (unq[0], unq[1], t.kind == "RANGEIN_START", end.kind == "RANGEIN_END"))
        if t.kind == "QUOTED":
            self.take()
            slop = 0
            if self.peek().kind == "FUZZY_SLOP":
                try:
                    slop = int(float(self.take().image[1:]))
                except ValueError:
                    slop = 0
            if self.peek().kind == "CARAT":
                self.take()
                self.take("NUMBER")
            return _field_query(field, _unescape(t.image[1:-1]), True, slop)
        raise QueryParseError(f"unexpected {t.kind}")

    @staticmethod
    def bare(field: str, t: Tok, slop: str | None):
        image = t.image
        if t.kind == "BAREOPER":
            image = image[0]
        if t.kind in ("STAR", "WILDTERM"):
            if field == "*" and image == "*":
                return ("all",)
            if image.startswith(("*", "?")):
                raise QueryParseError("a wildcard cannot start a term")
            return ("multi", field, "wildcard", _normalize(image))
        if t.kind == "PREFIXTERM":
            if image.startswith("*"):
                raise QueryParseError("a prefix cannot start with *")
            return ("multi", field, "prefix", _normalize(_unescape(image[:-1])))
        if t.kind == "REGEXPTERM":
            return ("multi", field, "regexp", _normalize(image[1:-1]))
        if slop is not None:
            try:
                sim = float(slop[1:]) if len(slop) > 1 else 2.0
            except ValueError:
                sim = 2.0
            if sim < 0 or (sim >= 1 and sim != int(sim)):
                raise QueryParseError("bad fuzzy similarity")
            edits = min(int(sim), 2) if sim >= 1 else 2
            return ("multi", field, "fuzzy", (_normalize(_unescape(image)), edits))
        return _field_query(field, _unescape(image), False)


_SMART_DOUBLE_QUOTES = str.maketrans({c: '"' for c in "“”„«»「」『』"})


def drop_unpaired_quotes(query: str) -> str:
    """Curly quotes become straight ones; an odd number of quotes means every quote is dropped."""
    q = (query or "").translate(_SMART_DOUBLE_QUOTES)
    return q.replace('"', "") if q.count('"') % 2 else q


def parse_query(query: str):
    """The query tree Lucene's classic QueryParser would build, or QueryParseError where it throws."""
    return _Parser(lex(query)).top()


# ---- 4. which tokens of the page match the query (Lucene's Matches semantics) ------------------------

def _wildcard_re(pattern: str):
    parts = []
    for ch in pattern:
        parts.append(".*" if ch == "*" else "." if ch == "?" else re.escape(ch))
    return re.compile("".join(parts), re.DOTALL)


def _edits(a: str, b: str, cap: int) -> int:
    """Damerau-Levenshtein distance with adjacent transpositions, stopped early above `cap`."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[-1]


class _Page:
    """A page's tokens, indexed by text, for matching query leaves."""

    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.by_text: dict[str, list[int]] = {}
        for i, t in enumerate(tokens):
            self.by_text.setdefault(t.text, []).append(i)

    def leaf(self, node) -> list[tuple[int, int, object]] | None:
        kind, fld = node[0], node[1]
        if fld != "content":
            return None
        if kind == "term":
            pos = self.by_text.get(node[2])
            return [(self.tokens[p].start, self.tokens[p].end, node[2], node[2]) for p in pos] if pos else None
        if kind == "phrase":
            terms, slop, key = node[2], node[3], " ".join(node[2])
            out = []
            for p in self.by_text.get(terms[0], []):
                if slop == 0:
                    if all(p + k < len(self.tokens) and self.tokens[p + k].text == terms[k] for k in range(len(terms))):
                        out += [(self.tokens[p + k].start, self.tokens[p + k].end, key, terms[k]) for k in range(len(terms))]
                else:  # sloppy phrase, approximated: the terms in order within a window
                    window = [i for i in range(p, min(len(self.tokens), p + len(terms) + slop))]
                    got, j = [], 0
                    for i in window:
                        if j < len(terms) and self.tokens[i].text == terms[j]:
                            got.append(i)
                            j += 1
                    if j == len(terms):
                        out += [(self.tokens[i].start, self.tokens[i].end, key, self.tokens[i].text) for i in got]
            return out or None
        # multi-term queries: every token matching the pattern, all under one key
        sub, value = node[2], node[3]
        if sub == "wildcard":
            rx_ = _wildcard_re(value)
            test = rx_.fullmatch
        elif sub == "prefix":
            test = lambda s, v=value: s.startswith(v)  # noqa: E731
        elif sub == "regexp":
            try:
                rx_ = re.compile(value)
            except re.error:
                return None
            test = rx_.fullmatch
        elif sub == "fuzzy":
            target, edits = value
            test = lambda s, t=target, e=edits: _edits(s, t, e) <= e  # noqa: E731
        else:  # range
            lo, hi, lo_in, hi_in = value
            test = lambda s: ((lo is None or s > lo or (lo_in and s == lo))  # noqa: E731
                              and (hi is None or s < hi or (hi_in and s == hi)))
        key = (sub, str(value))
        out = [(self.tokens[i].start, self.tokens[i].end, key, text)
               for text, idx in self.by_text.items() if test(text) for i in idx]
        return out or None

    def matches(self, node) -> list | None:
        """The matches of `node` in this page, or None when the page does not match it."""
        if node is None:
            return None
        if node[0] == "all":
            return []
        if node[0] != "bool":
            return self.leaf(node)
        clauses = node[1]
        must = [c for o, c in clauses if o == "MUST"]
        should = [c for o, c in clauses if o == "SHOULD"]
        if any(self.matches(c) is not None for o, c in clauses if o == "MUST_NOT"):
            return None
        out = []
        for c in must:
            m = self.matches(c)
            if m is None:
                return None
            out += m
        got = [m for m in (self.matches(c) for c in should) if m is not None]
        if not must and not got:
            return None
        for m in got:
            out += m
        return out


# ---- 5. the UnifiedHighlighter: passages, scores, the best 50, the format -----------------------------

_K1, _B, _PIVOT = np.float32(1.2), np.float32(0.75), np.float32(87.0)
_ONE = np.float32(1.0)


def _f(x) -> np.float32:
    return np.float32(x)


def _weight(content_len16: int, freq_in_doc: int = 1) -> np.float32:
    num_docs = _ONE + _f(content_len16) / _PIVOT
    return (_K1 + _ONE) * _f(np.log(1.0 + (float(num_docs) + 0.5) / (freq_in_doc + 0.5)))


def _tf(freq: int, passage_len16: int) -> np.float32:
    norm = _K1 * ((_ONE - _B) + _B * (_f(passage_len16) / _PIVOT))
    return _f(freq) / (_f(freq) + norm)


def _norm(start16: int) -> np.float32:
    return _ONE + _ONE / _f(np.log(float(_PIVOT + _f(start16))))


@dataclass
class Passage:
    start: int = -1
    end: int = -1
    matches: list = field(default_factory=list)
    score: float = 0.0


class _Utf16:
    """Code-point offsets to Java's UTF-16 offsets (identical unless the text holds astral characters)."""

    def __init__(self, text: str):
        self.table = None
        if _ASTRAL.search(text):
            self.table = np.concatenate([[0], np.cumsum([2 if ord(c) > 0xFFFF else 1 for c in text])])

    def __call__(self, i: int) -> int:
        return i if self.table is None else int(self.table[i])


_PAGE_CACHE: dict = {}
_PAGE_CACHE_SIZE = 512


def _page_data(content: str) -> tuple["_Page", list[int]]:
    """A page's tokens and sentence boundaries, cached: one question's searches often return the same pages."""
    key = (content, SENTENCE_RULES.get("rules"), SENTENCE_RULES.get("newline_breaks"),
           SENTENCE_RULES.get("digit_starts"), SENTENCE_RULES.get("any_after_period"))
    hit = _PAGE_CACHE.get(key)
    if hit is None:
        hit = (_Page(tokenize(content)), sentence_bounds(content))
        if len(_PAGE_CACHE) >= _PAGE_CACHE_SIZE:
            _PAGE_CACHE.clear()
        _PAGE_CACHE[key] = hit
    return hit


def highlight(tree, content: str, max_passages: int = MAX_PASSAGES) -> str | None:
    """The highlighter's formatted summary of `content` for a parsed query, or None for empty content."""
    if not content:
        return None
    n = len(content)
    u16 = _Utf16(content)
    page, bounds = _page_data(content)
    found = page.matches(tree)
    passages: list[Passage] = []
    if found:
        found = sorted(set(found), key=lambda m: (m[0], m[1], str(m[2])))
        content_len16 = u16(n)
        w = _weight(content_len16)
        by_doc = SENTENCE_RULES.get("weight_by_doc_freq", False)
        if by_doc:  # postings offsets: one key per real term, weighted by its count in the page
            found = [(s_, e_, tok, tok) for s_, e_, _k, tok in found]
            weights = {tok: _weight(content_len16, len(page.by_text.get(tok, ()))) for _s, _e, tok, _t in found}
        heap: list[tuple] = []  # (score, start16, seq, passage): Java's queue order, score then start
        seq = 0

        def score(p: Passage) -> np.float32:
            counts: dict = {}
            for _s, _e, key, _t in p.matches:
                counts[key] = counts.get(key, 0) + 1
            total = np.float32(0.0)
            length16 = u16(p.end) - u16(p.start)
            for key, c in counts.items():
                total = _f(total + _tf(c, length16) * (weights[key] if by_doc else w))
            return _f(total * _norm(u16(p.start)))

        def maybe_add(p: Passage) -> Passage:
            nonlocal seq
            if p.start == -1:
                return p
            p.score = float(score(p))
            if len(heap) == max_passages and p.score < heap[0][0]:
                return Passage()
            seq += 1
            heapq.heappush(heap, (p.score, u16(p.start), seq, p))
            if len(heap) > max_passages:
                heapq.heappop(heap)
            return Passage()

        cur, last_end, first = Passage(), 0, True
        for start, end, key, tok in found:
            if start >= cur.end:
                cur = maybe_add(cur)
                center = start + (end - start) // 2
                at = max(start + 1, center)
                prec = bounds[bisect.bisect_left(bounds, at) - 1]
                if first and SENTENCE_RULES.get("first_passage_quirk", True) and SENTENCE_RULES.get("rules") == "jdk":
                    prec = max(prec, safe_point(content, at))  # Java's empty-cache backward scan
                first = False
                foll = bounds[bisect.bisect_right(bounds, min(end - 1, center))]
                cur.start = min(start, max(prec, last_end))
                last_end = max(end, min(foll, n))
                cur.end = last_end
            cur.matches.append((start, end, key, tok))
        maybe_add(cur)
        passages = sorted((item[3] for item in heap), key=lambda p: p.start)
    if not passages:  # no match: the first sentences, unhighlighted
        passages = [Passage(a, b) for a, b in zip(bounds[:max_passages], bounds[1:max_passages + 1])]
    out, pos = [], 0
    for p in passages:
        if p.start > pos and pos > 0:
            out.append(ELLIPSIS)
        out.append(content[p.start:max(p.start, p.end)])
        pos = p.end
    return "".join(out)


def snippet(query: str, content: str, chars: int = 180, max_passages: int = MAX_PASSAGES) -> str:
    """The search-result snippet their service showed for one page."""
    try:
        tree = parse_query(drop_unpaired_quotes(query))
    except QueryParseError:
        return (content or "")[:chars]
    out = highlight(tree, content, max_passages)
    return (content if out is None else out.strip())[:chars]
