"""qrkit/filters.py: which released trajectories the student learns from, and in what order.

The filters run in a fixed order so the funnel can be printed step by step. Each one keeps a trajectory
that a 4B model on one GPU can learn from and that teaches searching, not guessing. The selection order
is sealed with the hypotheses: questions in a seeded order, one eligible trajectory per question drawn at
random, the teacher-demo questions and the held-out trajectories set aside first.
"""

from __future__ import annotations

import random

from . import answers, config

# (name, test on one trajectory's feature row); applied in this order
FILTERS = [
    ("converts cleanly (no call in a wrong channel, a result after every call)", lambda r: r["converted"]),
    ("has an Exact Answer line", lambda r: isinstance(r["exact_answer"], str)),
    ("names no attached file", lambda r: not r["attached_file"]),
    (f"gold answer of {config.SHORT_ANSWER_CHARS} characters or fewer", lambda r: r["gold_chars"] <= config.SHORT_ANSWER_CHARS),
    ("correct by the answer rule", lambda r: r["correct"]),
    ("at most 5 tool errors", lambda r: r["tool_errors"] <= 5),
    (f"{config.MAX_TRAIN_TOKENS:,} tokens or fewer", lambda r: r["tokens"] is not None and r["tokens"] <= config.MAX_TRAIN_TOKENS),
    ("the answer appears in a page it read", lambda r: r["answer_seen_at"] is not None),
    ("no BrowseComp-Plus answer or URL inside", lambda r: r["bc_answers"] == 0 and r["bc_urls"] == 0),
]


def apply_filters(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep the rows passing every filter; also return the funnel (rows and questions after each step)."""
    funnel = [{"step": "released (seeds 42 and 43)", "rows": len(rows), "questions": len({r["qid"] for r in rows})}]
    kept = rows
    for name, test in FILTERS:
        kept = [r for r in kept if test(r)]
        funnel.append({"step": name, "rows": len(kept), "questions": len({r["qid"] for r in kept})})
    return kept, funnel


def answer_seen_at(messages: list[dict], gold: str) -> int | None:
    """The 1-based index of the first tool result whose text contains the gold answer, or None."""
    g = answers.normalize_answer(gold).split()
    if not g:
        return None
    k = 0
    for m in messages:
        if m["role"] != "tool":
            continue
        k += 1
        words = answers.normalize_answer(m["content"]).split()
        for start in range(len(words) - len(g) + 1):
            if words[start:start + len(g)] == g:
                return k
    return None


def select_in_order(eligible: list[dict], demo_pool: list[int], seed: int = config.SELECTION_SEED) -> dict:
    """The sealed selection.

    1. The teacher-demo questions are drawn first, from `demo_pool` (short-answer questions), and removed.
    2. The remaining questions are shuffled; for each, one eligible trajectory is drawn at random.
    3. The first `HELD_OUT` trajectories form the held-out loss set; the rest are the training order.
    """
    rng = random.Random(seed)
    demo = sorted(rng.sample(sorted(set(demo_pool)), config.TEACHER_DEMO_QUESTIONS))
    by_q: dict[int, list[dict]] = {}
    for r in eligible:
        if r["qid"] not in demo:
            by_q.setdefault(r["qid"], []).append(r)
    qids = sorted(by_q)
    rng.shuffle(qids)
    picked = []
    for q in qids:
        options = sorted(by_q[q], key=lambda r: r["seed"])
        picked.append(options[rng.randrange(len(options))])
    keys = [(r["qid"], r["seed"]) for r in picked]
    return {"demo_questions": demo, "held_out": keys[:config.HELD_OUT], "train_order": keys[config.HELD_OUT:]}
