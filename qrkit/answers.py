"""qrkit/answers.py: normalize answers and decide, by a strict rule, whether a trajectory answered correctly.

The released trajectories carry no correctness label. The rule here only labels the training pool, so it
favours precision over recall: a trajectory counts as correct only when its 'Exact Answer' says the same
thing as the gold answer after normalization. The rule is audited against the Qwen judge on 200 items,
and its precision and recall are printed in the notebook. BrowseComp-Plus is never scored with this rule;
the judges score it.
"""

from __future__ import annotations

import re
import string
import unicodedata

_PUNCT = set(string.punctuation) | set("‘’“”–—…·•«»")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")


def strip_boxed(answer: str) -> str:
    """`\\boxed{X}` becomes X; anything else is returned stripped."""
    s = (answer or "").strip()
    hit = re.fullmatch(r"\\boxed\{(.*)\}", s, flags=re.DOTALL)
    return hit.group(1).strip() if hit else s


def normalize_answer(text: str) -> str:
    """Lower case, Unicode NFKC, accents folded, punctuation and articles removed, spaces collapsed,
    and thousands separators dropped from numbers."""
    s = unicodedata.normalize("NFKC", strip_boxed(text or "")).lower()
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = "".join(" " if ch in _PUNCT else ch for ch in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _as_number(s: str) -> float | None:
    t = s.replace(" ", "")
    return float(t) if _NUMBER.match(t) else None


def rule_match(prediction: str | None, gold: str) -> bool:
    """True when the prediction states the gold answer: equal after normalization, the same number, or the
    gold's words all present in a prediction at most 3 words longer than the gold."""
    if not isinstance(prediction, str) or not isinstance(gold, str) or not prediction.strip():
        return False  # pandas hands a missing answer over as NaN, a float, which is truthy
    p, g = normalize_answer(prediction), normalize_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    pn, gn = _as_number(p), _as_number(g)
    if pn is not None and gn is not None:
        return abs(pn - gn) <= 1e-9 * max(1.0, abs(gn))
    pw, gw = p.split(), g.split()
    if len(pw) > len(gw) + 3:
        return False
    # the gold's words must appear in order and contiguously in the prediction
    for start in range(len(pw) - len(gw) + 1):
        if pw[start:start + len(gw)] == gw:
            return True
    return False


def parse_confidence(final_text: str) -> float | None:
    """The stated confidence (0 to 1) from a final message's 'Confidence:' line, or None."""
    hit = re.search(r"confidence\**\s*[:：]\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*%", final_text or "", re.IGNORECASE)
    if not hit:
        return None
    return min(100.0, float(hit.group(1))) / 100.0
