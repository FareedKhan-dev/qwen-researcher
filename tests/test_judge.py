"""tests/test_judge.py: the grader text, the verdict parser, agreement and kappa, the judge requests."""

import ast
import hashlib
from pathlib import Path

import pytest

from qrkit import clients, config, judge

ROOT = Path(__file__).resolve().parents[1]


def _runtime_template(path: Path) -> str:
    """Python's runtime value of GRADER_TEMPLATE in a downloaded source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", "") == "GRADER_TEMPLATE" for t in n.targets))
    value = node.value
    if isinstance(value, ast.Call):  # """...""".strip()
        return ast.literal_eval(value.func.value).strip()
    return ast.literal_eval(value)


def test_template_is_verbatim():
    """simple-evals (MIT) ships in third_party/. OpenResearcher's eval.py carries no licence and is not shipped, so
    the sha256 of its template, taken from their file during the study (notes/facts_log.md), stands in for it."""
    assert judge.GRADER_TEMPLATE == _runtime_template(ROOT / "third_party" / "simple_evals" / "browsecomp_eval.py")
    assert hashlib.sha256(judge.GRADER_TEMPLATE.encode("utf-8")).hexdigest().startswith("0f0023ee579b8c13")


def test_prompt_and_verdict():
    p = judge.prompt("Q?", "Exact Answer: 7", "7")
    assert "[question]: Q?" in p and "[response]: Exact Answer: 7" in p and "[correct_answer]: 7" in p
    assert judge.verdict("reasoning: same\ncorrect: yes\nconfidence: 90") is True
    assert judge.verdict("correct: no") is False
    assert judge.verdict("I cannot tell") is None
    assert judge.verdict("") is None


def test_agreement_and_kappa():
    a = [True, True, False, False]
    assert judge.agreement(a, a) == {"n": 4, "agreement": 1.0, "kappa": 1.0,
                                     "table": {"yes_yes": 2, "yes_no": 0, "no_yes": 0, "no_no": 2}}
    r = judge.agreement([True, True, True, False], [True, False, True, False])
    # po = 0.75, pa = 0.75, pb = 0.5, pe = 0.375 + 0.125 = 0.5, kappa = 0.5
    assert r["agreement"] == 0.75 and r["kappa"] == 0.5 and r["table"]["yes_no"] == 1
    with pytest.raises(ValueError):
        judge.agreement([], [])


def test_claude_params_leave_out_an_empty_system():
    msgs = [{"role": "user", "content": "x"}]
    body = clients.ClaudeClient.params(config.HAIKU, "", msgs, max_tokens=16)
    assert "system" not in body and body["thinking"] == {"type": "disabled"}
    body = clients.ClaudeClient.params(config.HAIKU, "be brief", msgs, max_tokens=16)
    assert body["system"] == "be brief"


def test_qwen_verdicts_with_a_fake_client():
    class Fake:
        def chat(self, model, messages, **kw):
            assert model == config.Q27B and kw["thinking"] is False and kw["temperature"] == 0.0
            text = "correct: yes" if "[correct_answer]: 7" in messages[0]["content"] else "no verdict here"
            return clients.Reply(True, text, [], model, kw["role"], 0.0, False, 0.2, 1, 200)
    out = judge.qwen_verdicts(Fake(), [("a", "q", "r", "7"), ("b", "q", "r", "8")], role="calibration")
    assert out["a"]["correct"] is True and out["b"]["correct"] is None
