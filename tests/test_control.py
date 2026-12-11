"""tests/test_control.py: the extra run after the main chain (amendment 6): when it starts, when it does not, what it changes."""

import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
GIT_BASH = Path(r"C:\Program Files\Git\usr\bin\bash.exe")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def control(monkeypatch):
    if os.name == "nt":
        monkeypatch.setenv("QR_BASH", str(GIT_BASH))
    sys.modules.pop("chain", None)  # read again, with the bash of this machine
    return load("control_under_test", ROOT / "vm" / "control.py")


def main_state(root: Path, status: str) -> Path:
    p = root / "runs" / "chain" / "state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"status": status, "steps": {"test_trained": {"ok": status == "done"}}}), encoding="utf-8")
    return p


def make(control, root: Path, minutes: float, command: str = "echo {seconds} >> ran.txt"):
    plan = {"latest_end": time.time() + 60 * minutes, "least_minutes": 30,
            "steps": [{"name": "again", "kind": "run", "command": command, "minutes": 1}]}
    return control.Control(plan, root=root, env_line="", poll_s=0.05)


def record(root: Path) -> dict:
    return json.loads((root / "runs" / "chain" / "control.json").read_text(encoding="utf-8"))


def test_it_waits_for_the_main_run_and_leaves_its_record_alone(control, tmp_path):
    p = main_state(tmp_path, "running")
    c = make(control, tmp_path, 45)
    t = threading.Thread(target=c.go)
    t.start()
    time.sleep(0.4)
    assert record(tmp_path)["status"] == "waiting" and not (tmp_path / "ran.txt").exists()
    main_state(tmp_path, "done")
    before = p.read_bytes()
    t.join(timeout=20)
    assert record(tmp_path)["status"] == "done" and p.read_bytes() == before
    assert 44 * 60 <= int((tmp_path / "ran.txt").read_text()) <= 45 * 60  # the time left went into the command


def test_it_is_skipped_without_time_or_without_a_finished_main_run(control, tmp_path):
    main_state(tmp_path / "late", "done")
    assert make(control, tmp_path / "late", 12).go() == "skipped"
    assert "12 minutes left" in record(tmp_path / "late")["why"] or "11 minutes left" in record(tmp_path / "late")["why"]
    main_state(tmp_path / "broken", "failed")
    assert make(control, tmp_path / "broken", 90).go() == "skipped"
    assert not list(tmp_path.rglob("ran.txt"))


def test_only_two_sampling_numbers_change(monkeypatch):
    from qrkit import config
    sealed = dict(config.SAMPLING)
    monkeypatch.setattr(config, "SAMPLING", dict(sealed))
    seen = {}
    monkeypatch.setitem(sys.modules, "eval_run", SimpleNamespace(main=lambda: seen.update(config.SAMPLING)))
    load("eval_general_under_test", ROOT / "vm" / "eval_general.py").main()
    assert {k: (sealed[k], v) for k, v in seen.items() if sealed[k] != v} == {"temperature": (0.6, 1.0), "presence_penalty": (0.0, 1.5)}


@pytest.fixture(scope="module")
def run_vm():
    sys.path.insert(0, str(ROOT / "scripts"))
    return load("run_vm_control_test", ROOT / "scripts" / "run_vm.py")


def test_the_control_asks_the_base_tests_questions_the_same_way(run_vm):
    plan = run_vm.control_plan(1e9, 15, 8)
    by = {s["name"]: s for s in plan["steps"]}
    assert list(by) == ["last_trained", "stop_trained", "serve_base_again", "last_base", "test_base_general"]
    asked = by["test_base_general"]["command"]
    trained = next(s for s in run_vm.plan(80, 90, 8)["steps"] if s["name"] == "test_trained")["command"]
    same = trained.replace("eval_run.py --model trained", "eval_general.py --model base").replace("runs/eval/trained_test", "runs/eval/base_general")
    assert asked == f"timeout -k 20 {{seconds}} {same.replace('logs/serve_trained.log', 'logs/serve_base_again.log')}; echo the control ended"
    assert by["test_base_general"]["needs_minutes"] == 30  # amendment 6
    later = run_vm.control_plan(1e9, 12, 8, end_hours=7.6)["steps"][-1]["needs_minutes"]
    assert abs(later - 54) < 1e-6  # 30 minutes before 7.2 hours are 54 before 7.6
    served = next(s for s in run_vm.plan(80, 90, 8)["steps"] if s["name"] == "serve_trained")["command"]
    assert by["serve_base_again"]["command"] == served.replace("runs/models/trained --served-model-name trained", "runs/models/base --served-model-name base")
    assert by["last_base"]["command"] == by["last_trained"]["command"].replace("trained", "base")


def test_a_step_without_its_minutes_is_left_out_and_noted(control, tmp_path):
    main_state(tmp_path, "done")
    c = make(control, tmp_path, 32)
    c.plan["steps"].append({"name": "long", "kind": "run", "command": "echo x >> long.txt", "minutes": 1, "needs_minutes": 40})
    assert c.go() == "done"
    assert (tmp_path / "ran.txt").exists() and not (tmp_path / "long.txt").exists()
    assert "40 needed" in record(tmp_path)["left_out"]["long"]


def test_the_last_turn_starts_where_the_record_stops_and_makes_room():
    import numpy as np
    from qrkit import template
    fa = load("final_answers_under_test", ROOT / "vm" / "final_answers.py")
    head, ending = template.encode("<|im_start|>assistant\n<think>\n"), template.encode(fa.LAST_WORDS)
    assert template.THINK_END in ending and template.TOOL_CALL not in ending
    turns = [[1000 + k] * 500 for k in range(8)]  # what stands between one turn of the model and the next
    ids = np.array([x for t in turns for x in (*t, *head)])
    prompt, gone = fa.last_turn(ids, head, ending, limit=10**6)
    assert gone == 0 and prompt == ids.tolist() + ending
    limit = fa.ROOM + len(ending) + 2600
    prompt, gone = fa.last_turn(ids, head, ending, limit=limit)
    assert gone == 3 and len(prompt) + fa.ROOM <= limit and prompt == ids.tolist()[: 5 * (500 + len(head))] + ending
    with pytest.raises(AssertionError):
        fa.last_turn(ids[:-1], head, ending, limit=10**6)


def test_the_vm_stays_while_the_control_waits_or_runs(run_vm, tmp_path):
    assert run_vm.control_status(tmp_path) == ""
    d = tmp_path / "runs_chain"
    d.mkdir()
    for status in ("waiting", "running", "done", "skipped", "failed"):
        (d / "control.json").write_text(json.dumps({"status": status}), encoding="utf-8")
        assert run_vm.control_status(tmp_path) == status
