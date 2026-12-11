"""tests/test_chain.py: the on-VM driver and its laptop side, with tiny shell steps and no network."""

import http.server
import importlib.util
import io
import json
import os
import sys
import tarfile
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GIT_BASH = Path(r"C:\Program Files\Git\usr\bin\bash.exe")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def chain(monkeypatch):
    if os.name == "nt":
        monkeypatch.setenv("QR_BASH", str(GIT_BASH))
    return load("chain_under_test", ROOT / "vm" / "chain.py")


def step(name, command, **kw):
    return {"name": name, "kind": "run", "command": command, "minutes": 1, **kw}


def make(chain, tmp_path, steps):
    return chain.Chain({"steps": steps}, root=tmp_path, env_line="", poll_s=0.1)


def state(tmp_path):
    return json.loads((tmp_path / "runs" / "chain" / "state.json").read_text(encoding="utf-8"))


def test_steps_run_in_order_and_are_recorded(chain, tmp_path):
    c = make(chain, tmp_path, [step("a", "echo one >> order.txt"), step("b", "echo two >> order.txt; echo said")])
    assert c.execute() == "done"
    assert (tmp_path / "order.txt").read_text().split() == ["one", "two"]
    assert "said" in (tmp_path / "logs" / "b.log").read_text()
    s = state(tmp_path)
    assert s["status"] == "done" and all(r["ok"] for r in s["steps"].values())


def test_a_failed_step_stops_the_chain_and_keeps_its_log(chain, tmp_path):
    steps = [step("a", "echo x >> order.txt"), step("b", "echo why it broke; exit 3"), step("c", "echo y >> order.txt")]
    assert make(chain, tmp_path, steps).execute() == "failed"
    s = state(tmp_path)
    assert s["status"] == "failed" and "exit code 3" in s["error"] and "why it broke" in s["error"]
    assert "c" not in s["steps"] and (tmp_path / "order.txt").read_text().split() == ["x"]


def test_a_restart_skips_finished_steps(chain, tmp_path):
    flaky = step("b", "test -f ready || { touch ready; exit 1; }")
    steps = [step("a", "echo x >> order.txt"), flaky, step("c", "echo y >> order.txt")]
    assert make(chain, tmp_path, steps).execute() == "failed"
    assert make(chain, tmp_path, steps).execute() == "done"  # a new process reads the same record
    assert (tmp_path / "order.txt").read_text().split() == ["x", "y"]
    assert make(chain, tmp_path, steps).execute(start_from="c") == "done"
    assert (tmp_path / "order.txt").read_text().split() == ["x", "y", "y"]


def test_a_step_past_its_time_limit_fails(chain, tmp_path):
    assert make(chain, tmp_path, [step("slow", "sleep 30", minutes=0.02)]).execute() == "failed"
    assert "ran past" in state(tmp_path)["error"]


def test_a_server_is_ready_only_under_its_own_name(chain, tmp_path, monkeypatch):
    names = iter([[], ["base"], ["trained"]])
    monkeypatch.setattr(chain, "served", lambda port: next(names))
    c = make(chain, tmp_path, [step("serve", "sleep 2", kind="serve", model="trained")])
    assert c.execute() == "done"
    assert next(names, "used up") == "used up"  # the answer as "base" did not count


def test_a_server_that_dies_fails_at_once(chain, tmp_path, monkeypatch):
    monkeypatch.setattr(chain, "served", lambda port: [])
    assert make(chain, tmp_path, [step("serve", "echo no memory; exit 1", kind="serve", model="m")]).execute() == "failed"
    assert "no memory" in state(tmp_path)["error"]


def test_served_reads_model_names(chain):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps({"data": [{"id": "base"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert chain.served(srv.server_port) == ["base"]
    finally:
        srv.shutdown()
    assert chain.served(1) == []


# ---- the laptop side ----
@pytest.fixture(scope="module")
def run_vm():
    sys.path.insert(0, str(ROOT / "scripts"))
    return load("run_vm_under_test", ROOT / "scripts" / "run_vm.py")


def test_the_plan_keeps_the_protocol(run_vm):
    p = run_vm.plan(60, 100, 8)
    by = {s["name"]: s for s in p["steps"]}
    assert list(by) == ["base_is_up", "test_base", "stop_base", "train", "merge", "reference_trained",
                        "serve_trained", "parity_trained", "test_trained"]
    assert "--launch-min 60" in by["test_base"]["command"] and "--same-as" not in by["test_base"]["command"]
    assert "--same-as runs/eval/base_test" in by["test_trained"]["command"]
    assert "--launch-min" not in by["test_trained"]["command"]
    assert all("--max-in-flight 8" in by[n]["command"] for n in ("test_base", "test_trained"))
    assert "--box-min 100" in by["train"]["command"] and "--adapter runs/train/main/final" in by["merge"]["command"]
    assert by["train"]["minutes"] > 100 and by["serve_trained"]["model"] == "trained"


def test_unpack_renames_and_refuses_odd_paths(run_vm, tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in ("runs/eval/base_test/results.jsonl", "logs/chain.log", "../outside.txt", "runs/train/main/log.jsonl"):
            data = name.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    assert run_vm.unpack(buf.getvalue(), tmp_path / "home") == 3
    assert (tmp_path / "home" / "runs_eval" / "base_test" / "results.jsonl").exists()
    assert (tmp_path / "home" / "logs" / "chain.log").exists() and not (tmp_path / "outside.txt").exists()


def fill(dest: Path, base_ids, trained_ids, launched, done=True):
    for run, ids in (("base_test", base_ids), ("trained_test", trained_ids)):
        d = dest / "runs_eval" / run
        (d / "tokens").mkdir(parents=True, exist_ok=True)
        (d / "results.jsonl").write_text("".join(json.dumps({"query_id": q, "end": "answered"}) + "\n" for q in ids),
                                         encoding="utf-8")
        for q in ids:
            (d / "tokens" / f"{q}.npy").write_bytes(b"x")
    (dest / "runs_eval" / "base_test" / "launched.jsonl").write_text(
        "".join(json.dumps({"query_id": q}) + "\n" for q in launched), encoding="utf-8")
    t = dest / "runs_train" / "main"
    t.mkdir(parents=True, exist_ok=True)
    (t / "log.jsonl").write_text(json.dumps({"event": "done" if done else "update"}) + "\n", encoding="utf-8")


def test_the_vm_is_deleted_only_after_a_complete_copy(run_vm, tmp_path):
    fill(tmp_path / "ok", ["1", "2"], ["2", "1"], ["1", "2"])
    assert run_vm.missing(tmp_path / "ok") == []
    fill(tmp_path / "short", ["1", "2"], ["1"], ["1", "2"])
    assert any("trained results" in x for x in run_vm.missing(tmp_path / "short"))
    fill(tmp_path / "untrained", ["1"], ["1"], ["1"], done=False)
    assert run_vm.missing(tmp_path / "untrained") == ["the end of the training log"]
    assert len(run_vm.missing(tmp_path / "empty")) >= 2
