"""Amendment 9's statistics: the ratio's bounds against amendment 8's bootstrap, and the verdict from made-up labels."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_fresh  # noqa: E402
import analyze_more  # noqa: E402


def _write(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_the_ratio_bounds_draw_the_same_resamples_as_amendment_8():
    a = [1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0]
    b = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1]
    mine, theirs = analyze_more.ratio_bounds(a, b), analyze_fresh.ratio_bootstrap(a, b)
    assert (mine["ratio"], mine["low"], mine["high"]) == (theirs["ratio"], theirs["low"], theirs["high"])
    assert mine["low"] <= mine["low_one_sided"] <= mine["ratio"] <= mine["high"]
    assert analyze_more.ratio_bounds([1, 0], [0, 0])["ratio"] is None and not analyze_more.h10([1, 0], [0, 0])["met"]


def test_the_verdict_counts_unfinished_questions_as_wrong_and_pools_the_58_only_as_exploratory(tmp_path):
    run, fresh_run = tmp_path / "more", tmp_path / "fresh"
    run.mkdir()
    fresh_run.mkdir()
    _write(run / "launched.jsonl", [{"query_id": q, "t": 0} for q in ("101", "102", "103", "104", "105", "106")])
    _write(run / "results.jsonl", [{"query_id": q, "end": "answered", "by": "searcher", "notes": [], "pages_read": 100 + i, "seconds": 600.0,
                                    "calls": {"search": 20, "open": 10}} for i, q in enumerate(("101", "102", "103", "104"))]
           + [{"query_id": "105", "end": "crash: ReadTimeout", "by": ""}])  # 106 never finished
    _write(fresh_run / "launched.jsonl", [{"query_id": q, "t": 0} for q in ("11", "12", "13", "14")])
    for d in (run, fresh_run):
        (d / "settings.json").write_text('{"last_step": "top3"}', encoding="utf-8")
    _write(tmp_path / "items.jsonl", [{"query_id": q, "answer": "Ada Lovelace"} for q in ("101", "102", "103", "104", "105", "106")])
    more = ([{"system": "base_more", "query_id": q, "qwen": v, "haiku": h} for q, v, h in (("101", True, True), ("102", True, True), ("103", False, False), ("104", None, True))]
            + [{"system": "base_more", "query_id": "105", "qwen": False, "haiku": False, "no_answer": True}]
            + [{"system": "reference", "query_id": q, "qwen": v, "haiku": v} for q, v in (("101", True), ("102", False), ("103", True), ("104", True), ("105", False), ("106", True))])
    fresh = ([{"system": "base_fresh", "query_id": q, "qwen": v, "haiku": v} for q, v in (("11", True), ("12", False), ("13", True), ("14", False))]
             + [{"system": "reference", "query_id": q, "qwen": v, "haiku": v} for q, v in (("11", True), ("12", True), ("13", True), ("14", False))])
    (tmp_path / "more.json").write_text(json.dumps({"rows": more}), encoding="utf-8")
    (tmp_path / "fresh.json").write_text(json.dumps({"rows": fresh}), encoding="utf-8")
    args = ["--judge", str(tmp_path / "more.json"), "--run", str(run), "--fresh-judge", str(tmp_path / "fresh.json"),
            "--fresh-run", str(fresh_run), "--out", str(tmp_path / "out.json"), "--items", str(tmp_path / "items.jsonl")]
    out = analyze_more.main(args)
    assert (out["N"], out["finished"], out["overlap_with_amendment8"]) == (6, 4, [])
    h = out["H10"]
    assert (h["n"], h["ours_right"], h["reference_right"], h["ours_only"], h["reference_only"]) == (6, 3, 4, 1, 2), "104 takes the second judge's label"
    assert h["ratio"] == 0.75 and h["met"] == (h["ratio_low_one_sided"] >= 0.8)
    assert out["primary"]["fallback_labels"] == {"base_more": 1, "reference": 0} and out["sensitivity"]["H10_second_judge"]["ours_right"] == 3
    pooled = out["exploratory"]["all_fresh"]
    assert (pooled["n"], pooled["ours_right"], pooled["reference_right"], pooled["ratio"]) == (10, 5, 7, round(5 / 7, 4))
    assert out["exploratory"]["settings_identical_to_amendment8"] and out["exploratory"]["cost_medians"]["pages_read"] == 101.5
    gap = out["exploratory"]["gap"]
    assert (gap["ours_right"], gap["reference_right"], gap["reference_only"]) == (3, 4, 2)
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["H10"]["reference_only"] == 2  # 103 and 106
    (run / "settings.json").write_text('{"last_step": "tournament"}', encoding="utf-8")
    assert not analyze_more.main(args)["exploratory"]["settings_identical_to_amendment8"]
