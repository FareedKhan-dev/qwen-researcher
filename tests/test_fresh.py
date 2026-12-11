"""Amendment 8's statistics: the Fisher exact test by hand, and the verdicts from a small set of made-up labels."""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_fresh  # noqa: E402

from qrkit import stats  # noqa: E402


def test_fisher_exact_by_hand():
    """The lady tasting tea: 3 of 4 against 1 of 4, or more extreme, is 17 of the 70 ways to split the cups."""
    assert stats.fisher_exact_greater(3, 4, 1, 4) == pytest.approx(17 / 70)
    assert stats.fisher_exact_greater(4, 4, 0, 4) == pytest.approx(1 / 70)
    assert stats.fisher_exact_greater(0, 4, 4, 4) == pytest.approx(1.0)
    assert stats.fisher_exact_greater(7, 34, 7, 34) > 0.5 > stats.fisher_exact_greater(16, 34, 7, 34)
    tail = sum(math.comb(23, i) * math.comb(51, 40 - i) for i in range(16, 24)) / math.comb(74, 40)
    assert stats.fisher_exact_greater(16, 40, 7, 34) == pytest.approx(tail)


def _write(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_the_verdicts_count_unfinished_questions_as_wrong_and_pair_only_what_both_had(tmp_path):
    base, trained = tmp_path / "base", tmp_path / "trained"
    base.mkdir()
    trained.mkdir()
    _write(base / "launched.jsonl", [{"query_id": q, "t": 0} for q in ("11", "12", "13", "14", "15", "16")])
    _write(base / "results.jsonl", [{"query_id": q, "end": "answered", "by": "searcher", "gold_noted": True} for q in ("11", "12")]
           + [{"query_id": "13", "end": "call limit", "by": "writer"}, {"query_id": "14", "end": "stuck", "by": "writer"},
              {"query_id": "15", "end": "crash: ReadTimeout", "by": ""}])  # 16 never finished
    _write(trained / "results.jsonl", [{"query_id": q, "end": "answered", "by": "searcher"} for q in ("11", "12", "13")])  # 14 never finished
    judged = ([{"system": "base_fresh", "query_id": q, "qwen": v, "haiku": v} for q, v in (("11", True), ("12", True), ("13", False), ("14", True))]
              + [{"system": "base_fresh", "query_id": "15", "qwen": False, "haiku": False, "no_answer": True}]
              + [{"system": "trained_fresh", "query_id": q, "qwen": v, "haiku": h} for q, v, h in (("11", True, True), ("12", False, False), ("13", None, True))]
              + [{"system": "reference", "query_id": q, "qwen": True, "haiku": True} for q in ("11", "12", "13", "14", "15", "16")])
    sealed = [{"system": "base", "query_id": str(q), "qwen": q <= 7, "haiku": q <= 7} for q in range(1, 35)]
    (tmp_path / "fresh.json").write_text(json.dumps({"rows": judged}), encoding="utf-8")
    (tmp_path / "test.json").write_text(json.dumps({"rows": sealed}), encoding="utf-8")
    out = analyze_fresh.main(["--judge", str(tmp_path / "fresh.json"), "--sealed", str(tmp_path / "test.json"), "--base", str(base),
                              "--trained", str(trained), "--out", str(tmp_path / "out.json")])
    assert (out["N"], out["base_finished"], out["trained_finished"]) == (6, 4, 3)
    assert (out["H8"]["new_right"], out["H8"]["n_new"], out["H8"]["old_right"], out["H8"]["n_old"]) == (3, 6, 7, 34)
    assert out["H8"]["p_one_sided"] == pytest.approx(stats.fisher_exact_greater(3, 6, 7, 34))
    assert (out["H9"]["n"], out["H9"]["trained_right"], out["H9"]["base_right"]) == (4, 2, 3), "13 takes the second judge's label, 14 counts as wrong"
    assert out["primary"]["fallback_labels"]["trained_fresh"] == 1 and out["sensitivity"]["H9_both_finished"]["n"] == 3
    assert out["exploratory"]["reference_right_on_N"] == 6 and out["exploratory"]["base_fresh"]["finished"] == 4
    ratio = out["exploratory"]["new_over_reference"]
    assert ratio["ratio"] == 0.5 and 0 <= ratio["low"] <= 0.5 <= ratio["high"] <= 1
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["H9"]["base_only"] == 2  # 12 and 14


def test_the_gap_to_the_reference_sorts_each_wrong_answer_by_how_far_ours_came(tmp_path):
    import gap_fresh
    base, trained = tmp_path / "base", tmp_path / "trained"
    base.mkdir()
    trained.mkdir()
    _write(base / "launched.jsonl", [{"query_id": q, "t": 0} for q in ("21", "22", "23", "24", "25")])
    _write(base / "results.jsonl", [
        {"query_id": "21", "end": "answered", "by": "searcher", "notes": []},
        {"query_id": "22", "end": "call limit", "by": "writer", "gold_found": True, "gold_read": True, "notes": [{"answer": "Ada Lovelace"}]},
        {"query_id": "23", "end": "call limit", "by": "writer", "gold_found": True, "notes": [{"answer": "none"}]},
        {"query_id": "24", "end": "stuck", "by": "writer", "notes": []}])  # 25 never finished
    _write(trained / "results.jsonl", [{"query_id": "21", "end": "answered", "by": "searcher", "notes": []}])
    _write(tmp_path / "items.jsonl", [{"query_id": q, "answer": "Ada Lovelace"} for q in ("21", "22", "23", "24", "25")])
    judged = ([{"system": "base_fresh", "query_id": q, "qwen": q == "21", "haiku": q == "21"} for q in ("21", "22", "23", "24")]
              + [{"system": "trained_fresh", "query_id": "21", "qwen": True, "haiku": True}]
              + [{"system": "reference", "query_id": q, "qwen": q != "24", "haiku": True} for q in ("21", "22", "23", "24", "25")])
    (tmp_path / "fresh.json").write_text(json.dumps({"rows": judged}), encoding="utf-8")
    out = gap_fresh.main(["--judge", str(tmp_path / "fresh.json"), "--base", str(base), "--trained", str(trained),
                          "--out", str(tmp_path / "gap.json"), "--items", str(tmp_path / "items.jsonl")])
    b = out["base_fresh"]
    assert (b["n"], b["ours_right"], b["reference_right"], b["both"], b["reference_only"], b["neither"]) == (5, 1, 4, 1, 3, 1)
    assert b["reference_only_reached"] == {"a note names the answer": 1, "page found, not read": 1, "not finished": 1}
    assert b["all_wrong_reached"]["page never found"] == 1 and b["wrong_by"] == {"writer": 3, "nobody": 1}
    assert out["trained_fresh"]["n"] == 4 and out["trained_fresh"]["ours_right"] == 1
