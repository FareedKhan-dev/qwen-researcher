"""Offline tests for the pieces Stage 0 relies on. No network, no keys, no BrowseComp-Plus text."""

from __future__ import annotations

import base64
import hashlib
import math

import pytest

from qrkit import agent, answers, bcplus, clients, config, contamination, convert, filters, stats, template


# ---- answers ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pred,gold,ok", [
    ("Hawthorn", "\\boxed{Hawthorn}", True),
    ("hawthorn.", "Hawthorn", True),
    ("The Beatles", "Beatles", True),
    ("1,234", "1234", True),
    ("Sneferu, Khufu, Khafre, Menkaure", "Sneferu, Khufu, Khafre, Menkaure", True),
    ("Gustave Courbet was born on 10 June 1819 in Ornans", "10 June 1819", False),  # too long to count
    ("Collingwood", "Hawthorn", False),
    (None, "Hawthorn", False),
    (float("nan"), "Hawthorn", False),
])
def test_rule_match(pred, gold, ok):
    assert answers.rule_match(pred, gold) is ok


def test_confidence_parse():
    assert answers.parse_confidence("Exact Answer: X\nConfidence: 92%") == pytest.approx(0.92)
    assert answers.parse_confidence("**Confidence:** 55 %") == pytest.approx(0.55)
    assert answers.parse_confidence("no confidence here") is None


# ---- conversion and the token builder ---------------------------------------------------------------------

def _row():
    text = lambda t: [{"text": t}]
    tools = {"browser": {"description": config.BROWSER_DESCRIPTION}}
    return {"qid": "7", "question": "q", "answer": "\\boxed{Paris}", "messages": [
        {"role": "system", "channel": None, "recipient": None, "content_type": None, "name": None,
         "content": [{"text": None, "tools": tools}]},
        {"role": "developer", "channel": None, "recipient": None, "content_type": None, "name": None,
         "content": text(config.ANSWER_FORMAT)},
        {"role": "user", "channel": None, "recipient": None, "content_type": None, "name": None,
         "content": text("Question: What is the capital of France?")},
        {"role": "assistant", "channel": "analysis", "recipient": None, "content_type": None, "name": None,
         "content": text("We should search.")},
        {"role": "assistant", "channel": "analysis", "recipient": None, "content_type": None, "name": None,
         "content": text("Search for the capital.")},
        {"role": "assistant", "channel": "analysis", "recipient": "browser.search", "content_type": "code",
         "name": None, "content": text('{"query": "capital of France", "topn": 10}')},
        {"role": "tool", "channel": "analysis", "recipient": "assistant", "content_type": None,
         "name": "browser.search", "content": text("[0] capital of France (web-search://ts=1)\nL0: Paris\n")},
        {"role": "assistant", "channel": "analysis", "recipient": None, "content_type": None, "name": None,
         "content": text("Open it.")},
        {"role": "assistant", "channel": "analysis", "recipient": "browser.open", "content_type": "code",
         "name": None, "content": text('{"cursor": 0, "id": 3, "view_source": false}')},
        {"role": "tool", "channel": "analysis", "recipient": "assistant", "content_type": None,
         "name": "browser.open", "content": text("[1] Doc 3 (https://x.org)\nL0: Paris is the capital.")},
        {"role": "assistant", "channel": "analysis", "recipient": None, "content_type": None, "name": None,
         "content": text("Done.")},
        {"role": "assistant", "channel": "final", "recipient": None, "content_type": None, "name": None,
         "content": text("Explanation: found it.\nExact Answer: Paris\nConfidence: 95%")},
    ]}


def test_convert_and_build_roundtrip():
    msgs = convert.harmony_to_qwen(_row())
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert msgs[2]["reasoning_content"] == "We should search.\n\nSearch for the capital."
    built = template.build_sequence(msgs)
    check = template.check_against_render(msgs, built)
    assert check["same_text"] and check["same_ids"]
    # supervised tokens decode to exactly the generation segments plus the final <|im_end|>
    sup = template.tokenizer().decode([i for i, k in zip(built["ids"], built["mask"]) if k])
    assert sup.count("</think>") == 3 and sup.endswith("Confidence: 95%<|im_end|>")
    assert "<tool_response>" not in sup and "Question:" not in sup
    # every call parses back with its types restored
    got = [agent.parse_turn(template.generation_text(m))["calls"] for m in msgs if m.get("tool_calls")]
    assert got == [[("browser.search", {"query": "capital of France", "topn": 10})],
                   [("browser.open", {"cursor": 0, "id": 3, "view_source": False})]]


def test_wrong_channel_row_is_refused():
    row = _row()
    row["messages"][5]["channel"], row["messages"][5]["recipient"] = "browser.search", "assistant<|channel|>analysis"
    with pytest.raises(convert.ConversionError):
        convert.harmony_to_qwen(row)


def test_empty_reasoning_differs_from_render_by_design():
    msgs = convert.harmony_to_qwen(_row())
    msgs[4]["reasoning_content"] = ""
    built = template.build_sequence(msgs)
    check = template.check_against_render(msgs, built)
    assert check["same_text"] and check["same_ids"] is None
    # the builder keeps inference's split: <think>, \n then \n, </think>; the render merges the newlines
    ids = built["ids"]
    k = [i for i in range(len(ids) - 1) if ids[i] == template.THINK][1]  # msgs[4] is the second turn
    assert ids[k:k + 4] == [template.THINK, 198, 198, template.THINK_END]


def test_no_mojibake_in_converted_text():
    msgs = convert.harmony_to_qwen(_row())
    text = template.build_sequence(msgs)["text"]
    assert "ã€" not in text and "â€" not in text
    assert not any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def test_token_prompt_appends_only():
    msgs = convert.harmony_to_qwen(_row())
    p = template.TokenPrompt(msgs)
    start = list(p.ids)
    gen = template.encode(template.generation_text(msgs[2]))
    p.add_generation(gen[:-1], template.TOOL_CALL_END)  # a server that drops the stop token
    p.add_result(msgs[3]["content"])
    assert p.ids[:len(start)] == start and p.ids[len(start):len(start) + len(gen)] == gen
    assert template.encode(template.between_text(msgs[3]["content"]))[0] == template.IM_END


# ---- the parser ------------------------------------------------------------------------------------------

def test_parse_turn_variants():
    xml = "plan\n</think>\n\n<tool_call>\n<function=browser.find>\n<parameter=pattern>\nfoo bar\n</parameter>\n" \
          "<parameter=cursor>\n4\n</parameter>\n</function>\n</tool_call>"
    t = agent.parse_turn(xml)
    assert t["calls"] == [("browser.find", {"pattern": "foo bar", "cursor": 4})] and t["think_closed"]
    js = 'x</think><tool_call>{"name": "browser.open", "arguments": {"id": "https://a.b/c"}}</tool_call>'
    assert agent.parse_turn(js)["calls"] == [("browser.open", {"id": "https://a.b/c"})]
    inside = "<tool_call>\n<function=browser.search>\n<parameter=query>\nq\n</parameter>\n</function>\n</tool_call>"
    t = agent.parse_turn(inside + "\n</think>\n\nExact Answer: x")
    assert t["calls"] == [] and t["calls_in_think"] == 1 and "Exact Answer" in t["content"]
    cut = agent.parse_turn("thinking that never ends")
    assert not cut["think_closed"] and cut["content"] == "" and cut["calls"] == []


# ---- statistics ------------------------------------------------------------------------------------------

def test_mcnemar_by_hand():
    a = [1] * 10 + [0] * 2 + [1] * 30 + [0] * 58
    b = [0] * 10 + [1] * 2 + [1] * 30 + [0] * 58
    r = stats.mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"], r["discordant"]) == (10, 2, 12)
    assert r["p_one_sided"] == pytest.approx(sum(math.comb(12, i) for i in range(10, 13)) / 2 ** 12)
    assert r["p_two_sided"] == pytest.approx(2 * sum(math.comb(12, i) for i in range(0, 3)) / 2 ** 12)


def test_no_detectable_gain_when_too_few_questions_differ():
    """With 5 of 34 questions differing even a clean sweep is found only 57% of the time."""
    assert 0.5 < stats.mcnemar_power(34, 5 / 34, 5 / 34) < 0.6
    assert stats.detectable_gain(34, 5 / 34) is None
    assert 0.19 < stats.detectable_gain(34, 0.2) < 0.2


def test_power_and_detectable_gain_are_monotone():
    assert stats.mcnemar_power(150, 0.0, 0.25) <= 0.05 + 1e-9
    assert stats.mcnemar_power(150, 0.12, 0.25) > stats.mcnemar_power(150, 0.06, 0.25)
    g100, g200 = stats.detectable_gain(100, 0.25), stats.detectable_gain(200, 0.25)
    assert 0.08 < g200 < g100 < 0.18


def test_wilson_kappa_wilcoxon_ece():
    lo, hi = stats.wilson(45, 100)
    assert lo == pytest.approx(0.3561, abs=1e-3) and hi == pytest.approx(0.5476, abs=1e-3)
    assert stats.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    w = stats.wilcoxon_signed_rank([5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6])
    assert w["n"] == 6 and w["p"] < 0.05
    assert stats.ece([0.9, 0.9, 0.1, 0.1], [True, True, False, False]) == pytest.approx(0.1)


# ---- the budget guard --------------------------------------------------------------------------------------

def test_guard_refuses_past_caps(tmp_path, monkeypatch):
    store = clients.Store(tmp_path / "m.sqlite")
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    clients.guard(store, "qwen", "judge", 0.2)
    store.record(provider="qwen", role="judge", cost=89.9)
    with pytest.raises(clients.BudgetExceeded):
        clients.guard(store, "qwen", "judge", 0.2)  # the judge sub-cap is 90
    clients.guard(store, "qwen", "teacher", 0.2)
    with pytest.raises(clients.BudgetExceeded):
        clients.guard(store, "qwen", "unknown-stage", 0.2)
    (tmp_path / "STOP").write_text("x", encoding="utf-8")
    with pytest.raises(clients.Stopped):
        clients.guard(store, "qwen", "teacher", 0.2)


def test_cache_only_never_spends(tmp_path, monkeypatch):
    store = clients.Store(tmp_path / "m.sqlite")
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    clients.set_cache_only(True)
    try:
        with pytest.raises(clients.CacheMiss):
            clients.guard(store, "claude", "judge", 0.001)
    finally:
        clients.set_cache_only(False)


# ---- BrowseComp-Plus decryption, contamination, filters -----------------------------------------------------

def test_decrypt_inverts_the_cards_scheme():
    password, plain = "test password", "a short secret"
    digest = hashlib.sha256(password.encode()).digest()
    data = plain.encode()
    key = (digest * (len(data) // len(digest) + 1))[: len(data)]
    cipher = base64.b64encode(bytes(a ^ b for a, b in zip(data, key))).decode()
    assert bcplus._decrypt(cipher, password) == plain


def test_contamination_checks():
    train = {1: "one two three four five six seven eight nine ten eleven twelve thirteen fourteen", 2: "unrelated words"}
    test = {"a": "zero one two three four five six seven eight nine ten eleven twelve thirteen"}
    assert contamination.ngram_overlap(train, test) == [(1, "a", 1)]
    sims = contamination.tfidf_max(train, test)
    assert sims[1][0] > sims[2][0]
    assert contamination.normalize_url("https://www.Example.org/a/b/?x=1") == "example.org/a/b"
    hit = contamination.answer_scan("we opened https://example.org/a/b today", {"long answer string"}, {"example.org/a/b"})
    assert hit == {"answers": 0, "urls": 1}


def test_answer_seen_and_selection_are_deterministic():
    msgs = convert.harmony_to_qwen(_row())
    assert filters.answer_seen_at(msgs, "\\boxed{Paris}") == 1
    assert filters.answer_seen_at(msgs, "Lyon") is None
    eligible = [{"qid": q, "seed": s} for q in range(100) for s in (42, 43)]
    a = filters.select_in_order(eligible, demo_pool=list(range(100)))
    b = filters.select_in_order(eligible, demo_pool=list(range(100)))
    assert a == b and len(a["demo_questions"]) == config.TEACHER_DEMO_QUESTIONS
    assert not set(a["demo_questions"]) & {q for q, _ in a["held_out"] + a["train_order"]}
    assert len(a["held_out"]) == config.HELD_OUT
