"""qrkit/contamination.py: make sure nothing the student trains on gives away a BrowseComp-Plus question.

Three checks, all on the laptop:
1. A training question that shares any 13-word sequence with a BC+ question is excluded.
2. A training question whose TF-IDF cosine to some BC+ question is 0.6 or more is flagged, read by hand,
   and excluded unless the reading clears it.
3. A selected trajectory whose text holds a BC+ answer (12 characters or more after normalization) or
   opens a BC+ gold or evidence URL is excluded.
Only ids, scores and counts leave this module.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from . import config


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def ngrams(text: str, n: int = config.NGRAM) -> set[str]:
    w = _words(text)
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def ngram_overlap(train: dict, test: dict, n: int = config.NGRAM) -> list[tuple]:
    """(train id, test id, shared n-grams) for every pair sharing at least one n-gram."""
    index: dict[str, set] = {}
    for tid, text in test.items():
        for g in ngrams(text, n):
            index.setdefault(g, set()).add(tid)
    hits: dict[tuple, int] = {}
    for qid, text in train.items():
        for g in ngrams(text, n):
            for tid in index.get(g, ()):
                hits[(qid, tid)] = hits.get((qid, tid), 0) + 1
    return sorted((q, t, c) for (q, t), c in hits.items())


def tfidf_max(train: dict, test: dict) -> dict:
    """For each training question: its highest cosine to any BC+ question, and which one."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    tr_ids, te_ids = list(train), list(test)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, stop_words="english")
    vec.fit([train[i] for i in tr_ids] + [test[i] for i in te_ids])
    sims = linear_kernel(vec.transform([train[i] for i in tr_ids]), vec.transform([test[i] for i in te_ids]))
    best = sims.argmax(axis=1)
    return {qid: (float(sims[k, best[k]]), te_ids[best[k]]) for k, qid in enumerate(tr_ids)}


_URL = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&*+,;=%]+")  # RFC 3986 characters only


def normalize_url(url: str) -> str:
    """Scheme, `www.`, query string and trailing slashes dropped, lower case."""
    raw = (url or "").strip()
    try:
        parts = urlsplit(raw)
        host, path = parts.netloc, parts.path
    except ValueError:  # a host glued to text that is not a valid hostname
        rest = re.sub(r"^[a-z]+://", "", raw, flags=re.IGNORECASE)
        host, _, path = rest.partition("/")
        path = "/" + path.split("?")[0].split("#")[0]
    return f"{host.lower().removeprefix('www.')}{path.rstrip('/')}".lower()


def answer_scan(text: str, answers: set[str], urls: set[str]) -> dict:
    """BC+ answers and BC+ gold or evidence URLs found in one trajectory's text."""
    flat = " " + " ".join(_words(text)) + " "
    found_answers = sum(1 for a in answers if f" {a} " in flat)  # whole words only, never inside a word
    seen_urls = {normalize_url(u) for u in _URL.findall(text or "")}
    return {"answers": found_answers, "urls": len(seen_urls & urls)}


def bcplus_targets(rows) -> tuple[set[str], set[str]]:
    """The scan's targets from the decrypted BC+ rows: long normalized answers and gold or evidence URLs."""
    answers = {a for a in (" ".join(_words(r["answer"])) for r in rows) if len(a) >= 12}
    urls = {normalize_url(d["url"]) for r in rows for d in r["gold"] + r["evidence"] if d.get("url")}
    return answers, urls
