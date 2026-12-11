"""eval_reading.main and reader_test.main end to end against a fake vLLM server that plays all three roles.

The server knows the role from the prompt: the reader's task, the writer's task, or the searcher's growing context. It
answers the way a small model might, with one endless thought, so the whole path from tokens to records is walked.
"""

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vm"))
import eval_reading  # noqa: E402
import reader_test  # noqa: E402

from qrkit import config, reading, template  # noqa: E402
from qrkit.browser import dense, passages  # noqa: E402

SEARCH = "I look.\n</think>\n\n" + template.call_text("browser.search", {"query": "lighthouse keeper"})


class _Model(BaseHTTPRequestHandler):
    bodies: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        self.bodies.append(body)
        tok = template.tokenizer()
        text = tok.decode(body["prompt"])
        if "You compare two pages" in text:
            reply = "A: x\nB: y\nBetter: A"
        elif "You plan searches" in text:
            reply = "The clues are two.\n</think>\n\n1. a keeper from an island\n2. the first light of 1871"
        elif "Write exactly" in text or "Then write exactly" in text:
            reply = "Facts: Grace lit it in 1871\nAnswer: Grace\nMatch: strong" if "Grace" in text.split("The page:")[1] else "Facts: none\nAnswer: none\nMatch: none"
        elif ("Compare the candidates" in text or "best matches a researcher found" in text) and "Explanation:" not in text.split("<|im_start|>assistant")[-1]:
            reply = "thinking without an end " * 900
        elif "Compare the candidates" in text or "best matches a researcher found" in text:
            reply = " it fits the notes\nExact Answer: Grace\nConfidence: 55%"
        elif text.endswith("<parameter=query>\n"):
            reply = "who lit it first\n</parameter>\n</function>\n</tool_call>"
        elif "ends with an answer" in text and text.count("<tool_response>") >= 1:
            reply = "Good.\n</think>\n\nExplanation: it fits\nExact Answer: Grace\nConfidence: 95%"
        elif text.count("<tool_response>") == 1:
            reply = "round and round. " * 900
        else:
            reply = SEARCH
        ids = template.encode(reply)
        cut = len(ids) > body["max_tokens"]
        ids = ids[:body["max_tokens"]]
        stop = None if cut else (ids[-1] if ids[-1] == template.TOOL_CALL_END else template.IM_END)
        if stop == template.TOOL_CALL_END:
            ids = ids[:-1]  # vLLM leaves the stop token out; the client has to put it back
        out = json.dumps({"choices": [{"token_ids": ids, "finish_reason": "length" if cut else "stop", "stop_reason": stop}], "usage": {}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)


class _Engine:
    def __init__(self, *a, **k):
        pass

    def search(self, query, topn):
        return [(f"d{i}", 1.0) for i in range(12)][:topn]


@pytest.fixture()
def world(tmp_path, monkeypatch):
    _Model.bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    texts = [f"page {i} about towers" for i in range(12)]
    texts[6] = "Grace lit the northern lighthouse in 1871"
    pq.write_table(pa.table({"docid": [f"d{i}" for i in range(12)], "url": [f"http://x/{i}" for i in range(12)], "text": texts}), tmp_path / "c.parquet")
    (tmp_path / "runs" / "bcplus").mkdir(parents=True)
    items = tmp_path / "runs" / "bcplus" / "eval_items.jsonl"
    items.write_text("".join(json.dumps({"query_id": str(q), "split": "dev", "question": f"question {q} {'ends with an answer' if q % 2 else 'never ends'}",
                                         "answer": "Grace", "gold": ["d6"], "evidence": ["d2"]}) + "\n" for q in range(1, 7)), encoding="utf-8")
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(eval_reading, "ITEMS", items)
    monkeypatch.setattr(dense, "DenseSearcher", _Engine)
    monkeypatch.setattr(passages.Ranker, "load", classmethod(lambda cls, path=None: cls({"page": 50}, 100)))
    yield tmp_path, server.server_address[1]
    server.shutdown()


def _main(module, argv):
    old, sys.argv = sys.argv, [module.__name__] + argv
    try:
        module.main()
    finally:
        sys.argv = old


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_questions_run_to_an_answer_by_the_searcher_or_the_writer(world):
    tmp, port = world
    ids = tmp / "ids.jsonl"
    ids.write_text("".join(json.dumps({"query_id": q}) + "\n" for q in ("3", "2", "1", "4")), encoding="utf-8")
    common = ["--model", "m", "--port", str(port), "--corpus", str(tmp / "*.parquet"), "--index", "unused", "--out", str(tmp / "run"), "--ids", str(ids)]
    off = ["--set", "sweep=0", "--set", "replan=0", "--set", "first_pages=0"]
    _main(eval_reading, common + off + ["--max-in-flight", "3", "--set", "max_calls=4", "--set", "sampling.temperature=0.7"])
    rows = {r["query_id"]: r for r in _rows(tmp / "run" / "results.jsonl")}
    assert sorted(rows) == ["1", "2", "3", "4"]
    for q in ("1", "3"):  # one search, then an answer
        assert rows[q]["end"] == "answered" and rows[q]["by"] == "searcher" and rows[q]["answer"].endswith("Confidence: 95%")
        assert rows[q]["pages_read"] == 5 and not rows[q]["gold_read"] and rows[q]["evidence_read"]
    for q in ("2", "4"):  # the second turn never ends and is turned into a search, which reads on to the answer's page
        assert rows[q]["turns"][1]["forced"] and rows[q]["calls_log"][1]["args"]["query"] == "who lit it first"
        assert rows[q]["gold_found"] and rows[q]["gold_read"] and rows[q]["gold_noted"] and not rows[q]["gold_opened"]
        assert rows[q]["end"] == "call limit" and rows[q]["by"] == "writer"
        assert rows[q]["answer"].startswith("Explanation:") and "Exact Answer: Grace" in rows[q]["answer"]
        assert len(np.load(tmp / "run" / "tokens" / f"{q}.npy")) == rows[q]["prompt_tokens"]
    assert json.loads((tmp / "run" / "settings.json").read_text(encoding="utf-8"))["max_calls"] == 4
    searcher = [b for b in _Model.bodies if b["temperature"] == 0.7]
    reader = [b for b in _Model.bodies if b["temperature"] == 0.0]
    assert searcher and reader and searcher[0]["presence_penalty"] == 1.5 and len({b["seed"] for b in reader}) > 5
    n = len(_Model.bodies)
    _main(eval_reading, common)  # a rerun finds nothing left to do
    assert len(_Model.bodies) == n


def test_one_model_searches_and_another_reads_from_the_same_first_notes(world):
    tmp, port = world
    common = ["--port", str(port), "--corpus", str(tmp / "*.parquet"), "--index", "unused", "--split", "dev", "--limit", "2", "--set", "first_pages=8"]
    _main(eval_reading, common + ["--model", "base", "--out", str(tmp / "a")])
    _Model.bodies.clear()
    _main(eval_reading, common + ["--model", "trained", "--out", str(tmp / "b"), "--reader-model", "base", "--reader-port", str(port), "--notes-from", str(tmp / "a")])
    reader = [b for b in _Model.bodies if b["temperature"] == 0.0]
    assert {b["model"] for b in reader} == {"base"} and "trained" in {b["model"] for b in _Model.bodies}
    a, b = ({r["query_id"]: r for r in _rows(tmp / x / "results.jsonl")} for x in "ab")
    for q in a:
        assert a[q]["calls_log"][0]["read"] == b[q]["calls_log"][0]["read"] and b[q]["pages_read"] == a[q]["pages_read"] - 8
        assert (b[q]["model"], b[q]["reader"]) == ("trained", "base")


def test_the_second_system_gets_the_questions_the_first_one_finished_in_launch_order(world):
    tmp, _ = world
    run = tmp / "first"
    run.mkdir()
    (run / "launched.jsonl").write_text("".join(json.dumps({"query_id": q, "t": 0}) + "\n" for q in ("5", "2", "4", "5")), encoding="utf-8")
    (run / "results.jsonl").write_text("".join(json.dumps({"query_id": q}) + "\n" for q in ("4", "5")), encoding="utf-8")
    args = argparse.Namespace(ids=str(run / "launched.jsonl"), finished=True, split="dev", skip=0, limit=0)
    assert [x["query_id"] for x in eval_reading.questions(args)] == ["5", "4"]
    assert [x["query_id"] for x in eval_reading.questions(argparse.Namespace(**{**vars(args), "finished": False}))] == ["5", "2", "4"]


def test_the_chosen_sweep_runs_before_the_searcher(world):
    tmp, port = world
    (tmp / "reader.json").write_text(json.dumps({"reader_prompt": "clues", "scores": {}}), encoding="utf-8")
    (tmp / "planner.json").write_text(json.dumps({"sweep": 3, "ask_whole": True, "reach": {}}), encoding="utf-8")
    _main(eval_reading, ["--model", "m", "--port", str(port), "--corpus", str(tmp / "*.parquet"), "--index", "unused", "--out", str(tmp / "run"),
                         "--split", "dev", "--limit", "1", "--choice", str(tmp / "reader.json"), "--choice", str(tmp / "planner.json")])
    row = _rows(tmp / "run" / "results.jsonl")[0]
    assert [e["args"]["query"] for e in row["calls_log"]] == ["question 1 ends with an answer", "a keeper from an island", "the first light of 1871"]
    assert row["end"] == "answered" and row["gold_read"]
    kept = json.loads((tmp / "run" / "settings.json").read_text(encoding="utf-8"))
    assert (kept["reader_prompt"], kept["sweep"], kept["ask_whole"]) == ("clues", 3, True)


def test_the_planner_test_compares_the_ways_to_start(world):
    import planner_test

    tmp, port = world
    ids = tmp / "ids.jsonl"
    ids.write_text("".join(json.dumps({"query_id": str(q)}) + "\n" for q in range(1, 5)), encoding="utf-8")
    _main(planner_test, ["--model", "m", "--port", str(port), "--corpus", str(tmp / "*.parquet"), "--index", "unused", "--ids", str(ids), "--out", str(tmp / "pt")])
    choice = json.loads((tmp / "pt" / "choice_m.json").read_text(encoding="utf-8"))
    assert set(choice["reach"]) == set(planner_test.WAYS) and choice["sweep"] in (0, 5)
    assert all(v["gold"] == 4 for v in choice["reach"].values()), "twelve pages and 25 readings reach every page"
    assert planner_test.choose({"whole": {"gold": 30}, "planned": {"gold": 36}, "both": {"gold": 36}}) == {"sweep": 5, "ask_whole": True}
    assert planner_test.choose({"whole": {"gold": 30}, "planned": {"gold": 38}, "both": {"gold": 36}}) == {"sweep": 5, "ask_whole": False}


def test_the_reader_test_counts_and_chooses(world):
    tmp, port = world
    cases = tmp / "cases.jsonl"
    rows = [{"query_id": str(q), "docid": d, "label": label, "query": "lighthouse", "rank": 0} for q in range(1, 4)
            for d, label in (("d6", "gold"), ("d2", "evidence"), ("d3", "other"), ("d4", "other"))]
    cases.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    _main(reader_test, ["--model", "m", "--port", str(port), "--corpus", str(tmp / "*.parquet"), "--cases", str(cases), "--out", str(tmp / "rt")])
    choice = json.loads((tmp / "rt" / "choice_m.json").read_text(encoding="utf-8"))
    assert choice["passes"] and choice["reader_prompt"] in reading.READER_PROMPTS
    s = choice["scores"]["facts"]
    assert s["found"] == 1.0 and s["other_turned_down"] == 1.0 and s["false_answer"] == 0.0 and s["evidence_kept"] == 0.0
    assert len(_rows(tmp / "rt" / "replies.jsonl")) == 2 * len(rows)


def test_the_rule_for_the_choice():
    s = lambda found, false, down=0.6: {"found": found, "false_answer": false, "other_turned_down": down}  # noqa: E731
    assert reader_test.choose({"a": s(0.60, 0.2), "b": s(0.58, 0.1)})["reader_prompt"] == "b", "within three points the fewer false answers win"
    assert reader_test.choose({"a": s(0.65, 0.2), "b": s(0.58, 0.1)})["reader_prompt"] == "a"
    assert reader_test.choose({"a": s(0.45, 0.0)})["reader_prompt"] == "passage" and reader_test.choose({"a": s(0.9, 0.0, 0.2)})["reader_prompt"] == "passage"
