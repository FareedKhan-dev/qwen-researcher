"""tests/test_disputes.py: which answers go to the third judge, and what that judge is shown."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import settle_disputes  # noqa: E402

from qrkit import config, judge  # noqa: E402


def row(q, qwen, haiku, system="base"):
    return {"system": system, "query_id": q, "qwen": qwen, "haiku": haiku}


def test_only_disagreements_and_missing_verdicts_are_disputes():
    rows = [row("1", True, True), row("2", False, False), row("3", True, False), row("4", None, True), row("5", False, None)]
    assert [r["query_id"] for r in settle_disputes.disputes(rows)] == ["3", "4", "5"]


class FakeClaude:
    def __init__(self):
        self.seen = []

    def chat(self, model, system, messages, **kw):
        self.seen.append((model, system, messages, kw))
        text = messages[0]["content"]
        if "lost" in text:
            return SimpleNamespace(ok=False, text="")
        return SimpleNamespace(ok=True, text="reasoning: fine\ncorrect: yes" if "right one" in text else "correct: no")


def test_the_third_judge_sees_no_system_name_and_a_failed_reply_is_no_verdict():
    client = FakeClaude()
    work = [("base", "3", "which?", "right one", "gold"), ("trained", "4", "which?", "other", "gold"), ("trained", "9", "which?", "lost", "gold")]
    got = {(r["system"], r["query_id"]): r["correct"] for r in settle_disputes.settle(client, work)}
    assert got == {("base", "3"): True, ("trained", "4"): False, ("trained", "9"): None}
    for model, system, messages, kw in client.seen:
        assert model == config.SONNET and system == "" and kw["role"] == "dispute" and len(messages) == 1
    shown = sorted(m[0]["content"] for _, _, m, _ in client.seen)
    assert shown == sorted(judge.prompt(q, said, gold) for _, _, q, said, gold in work)  # the grader text and nothing else
