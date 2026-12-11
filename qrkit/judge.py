"""qrkit/judge.py: the BrowseComp grader, run by two judges that see the final message only.

The grader text is OpenAI's simple-evals BrowseComp template (MIT, `third_party/simple-evals-LICENSE`),
stored verbatim in `grader_template.txt` as Python's runtime value of `GRADER_TEMPLATE.strip()`.
OpenResearcher's eval.py carries the same text (checked equal in Stage 0, and again by the tests when the
downloaded copies are present). The verdict line is read with simple-evals' own pattern; a reply without
one is "no verdict", never "wrong".

Primary judge: Qwen3.8-27B, thinking off, temperature 0. Second judge: Claude Haiku 5.5 through the Batch
API, thinking off. Neither gets a system message: the template is the whole request, as in simple-evals.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config

GRADER_TEMPLATE = (Path(__file__).with_name("grader_template.txt")).read_text(encoding="utf-8")
VERDICT = re.compile(r"correct: (yes|no)")  # simple-evals' own pattern


def prompt(question: str, response: str, correct_answer: str) -> str:
    return GRADER_TEMPLATE.format(question=question, response=response, correct_answer=correct_answer)


def verdict(text: str) -> bool | None:
    """True for "correct: yes", False for "correct: no", None when the reply holds neither."""
    m = VERDICT.search(text or "")
    return None if m is None else m.group(1) == "yes"


def qwen_verdicts(client, items: list[tuple[str, str, str, str]], *, role: str, run: str = "",
                  workers: int = 8) -> dict[str, dict]:
    """items are (id, question, response, correct_answer). Returns id -> {"correct", "ok", "cached"}."""
    def one(item):
        iid, q, r, a = item
        rep = client.chat(config.Q27B, [{"role": "user", "content": prompt(q, r, a)}], role=role, run=run,
                          thinking=False, max_tokens=1024, temperature=0.0)
        return iid, {"correct": verdict(rep.text) if rep.ok else None, "ok": rep.ok, "cached": rep.cached,
                     "error": rep.error}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, items))


def claude_verdicts(client, items: list[tuple[str, str, str, str]], *, role: str, run: str = "") -> dict[str, dict]:
    """The same grading by Claude Haiku 5.5, all items in one batch at half price."""
    reqs = [(iid, "", [{"role": "user", "content": prompt(q, r, a)}]) for iid, q, r, a in items]
    replies = client.batch(config.HAIKU, reqs, role=role, run=run, max_tokens=1024)
    return {iid: {"correct": verdict(rep.text) if rep.ok else None, "ok": rep.ok, "cached": rep.cached,
                  "error": rep.error} for iid, rep in replies.items()}


def agreement(a: list[bool], b: list[bool]) -> dict:
    """Share of items two raters label alike, Cohen's kappa, and the 2 x 2 table (a's label first)."""
    if len(a) != len(b) or not a:
        raise ValueError("two non-empty label lists of the same length are needed")
    n = len(a)
    table = {"yes_yes": 0, "yes_no": 0, "no_yes": 0, "no_no": 0}
    for x, y in zip(a, b):
        table[f"{'yes' if x else 'no'}_{'yes' if y else 'no'}"] += 1
    po = (table["yes_yes"] + table["no_no"]) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "agreement": round(po, 4), "kappa": round(kappa, 4), "table": table}
