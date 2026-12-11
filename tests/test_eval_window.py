"""tests/test_eval_window.py: eval_run.main end to end against a fake vLLM server (amendment 1's launch rule).

A small HTTP server answers every completion with a finished answer turn after a short delay; the dense
searcher is replaced by a stand-in. Checked: questions launch only inside the window and every launched one
finishes, launches are recorded as they happen, a rerun after a lost result finishes exactly the missing
question without launching new ones, and --same-as runs exactly the other run's launched questions.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vm"))
import eval_run  # noqa: E402

from qrkit import template  # noqa: E402
from qrkit.browser import dense  # noqa: E402

DELAY_S = 0.4


class _Handler(BaseHTTPRequestHandler):
    answer_ids: list[int] = []

    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        body = b"vllm:num_preemptions_total 0\n"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        json.loads(self.rfile.read(n))
        time.sleep(DELAY_S)
        end = template.tokenizer().convert_tokens_to_ids("<|im_end|>")
        out = json.dumps({"choices": [{"token_ids": self.answer_ids, "finish_reason": "stop", "stop_reason": end}],
                          "usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 5}}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)


class _FakeSearcher:
    def __init__(self, *a, **k):
        self.matrix = np.zeros((2, 2))

    def search(self, query, topn):
        return [("d1", 1.0)]


@pytest.fixture()
def world(tmp_path, monkeypatch):
    ids = template.tokenizer().encode("thinking</think>\n\nExact Answer: 7<|im_end|>", add_special_tokens=False)
    _Handler.answer_ids = ids
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    pq.write_table(pa.table({"docid": ["d1"], "url": ["http://x/1"], "text": ["page one"]}), tmp_path / "c.parquet")
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps({"query_id": str(q), "split": "test", "question": f"q{q}", "answer": "7",
                                         "gold": [], "evidence": []}) + "\n" for q in range(1, 13)), encoding="utf-8")
    monkeypatch.setattr(eval_run, "ITEMS", items)
    monkeypatch.setattr(dense, "DenseSearcher", _FakeSearcher)
    yield tmp_path, server.server_address[1]
    server.shutdown()


def _run(tmp, port, out, *extra):
    argv = ["eval_run.py", "--model", "m", "--split", "test", "--out", str(tmp / out), "--port", str(port),
            "--corpus", str(tmp / "*.parquet"), "--index", "unused", "--kv-tokens", "1000000",
            "--max-in-flight", "2", *extra]
    old = sys.argv
    sys.argv = argv
    try:
        eval_run.main()
    finally:
        sys.argv = old


def _ids(path: Path) -> list[str]:
    return [json.loads(x)["query_id"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_window_drain_recovery_and_same_as(world):
    tmp, port = world
    _run(tmp, port, "base", "--launch-min", str(1.5 * DELAY_S / 60))  # two waves at two in flight
    launched = _ids(tmp / "base" / "launched.jsonl")
    rows = [json.loads(x) for x in (tmp / "base" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert 2 <= len(launched) < 12, "the window must stop launches before the list runs out"
    assert launched == [str(q) for q in range(1, len(launched) + 1)], "launched in the sealed order"
    assert sorted(r["query_id"] for r in rows) == sorted(launched), "every launched question ran to its end"
    assert {r["end"] for r in rows} == {"answered"} and all(r["answer"].endswith("Exact Answer: 7") for r in rows)

    lost = launched[1]  # a crash lost one result: a rerun finishes exactly that question and launches nothing new
    keep = [r for r in rows if r["query_id"] != lost]
    (tmp / "base" / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
    time.sleep(1.6 * DELAY_S)  # the original window is over
    _run(tmp, port, "base", "--launch-min", str(1.5 * DELAY_S / 60))
    assert _ids(tmp / "base" / "launched.jsonl") == launched, "N never changes on a rerun"
    assert sorted(_ids(tmp / "base" / "results.jsonl")) == sorted(launched)

    _run(tmp, port, "trained", "--same-as", str(tmp / "base"))
    assert sorted(_ids(tmp / "trained" / "results.jsonl")) == sorted(launched)
    assert sorted(_ids(tmp / "trained" / "launched.jsonl")) == sorted(launched)
