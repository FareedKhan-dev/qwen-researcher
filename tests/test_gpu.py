"""tests/test_gpu.py: the A6000's running-hour ledger and the cap check (no network, no keys)."""

import json

import pytest

from qrkit import config, gpu


def _ledger(tmp_path, events):
    p = tmp_path / "ledger.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return p


def test_running_hours_sum_only_running_intervals(tmp_path):
    p = _ledger(tmp_path, [
        {"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.5},
        {"t": 3600, "event": "hibernate", "vm": 1},          # 1 h running
        {"t": 7200, "event": "restore", "vm": 1, "usd_per_hour": 0.5},
        {"t": 9000, "event": "delete", "vm": 1},             # 0.5 h running
    ])
    assert gpu.running_hours(p, now=99999) == pytest.approx(1.5)
    assert gpu.spent(p, now=99999) == pytest.approx(1.5 * (0.5 + gpu.PUBLIC_IP_USD))


def test_an_open_interval_runs_until_now(tmp_path):
    p = _ledger(tmp_path, [{"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.5}])
    assert gpu.running_hours(p, now=1800) == pytest.approx(0.5)


def test_check_hours_refuses_past_the_cap(tmp_path, monkeypatch):
    p = _ledger(tmp_path, [{"t": 0, "event": "create", "vm": 1, "usd_per_hour": 0.5},
                           {"t": 7.5 * 3600, "event": "hibernate", "vm": 1}])
    monkeypatch.setattr(gpu, "LEDGER", p)
    assert config.VM_HARD_STOP_HOURS == 14.35  # 8.0 until D34, 9.35 until D36, 12.35 until D38; only a budget he agreed to changes it
    monkeypatch.setattr(config, "VM_HARD_STOP_HOURS", 8.0)
    gpu.check_hours(0.4)  # 7.9 h: allowed
    with pytest.raises(gpu.GpuHoursExceeded):
        gpu.check_hours(0.6)  # 8.1 h: refused


def test_the_card_asked_for_is_the_only_one_rented(monkeypatch):
    hub = object.__new__(gpu.Cloud)  # no key is read
    monkeypatch.setattr(hub, "stock", lambda: {"RTX-A6000-spot": 0, "RTX-A6000": 2, "L40-spot": 3, "L40": 1})
    assert hub.choose(card="L40", spot_only=True) == ("L40-spot", 0.80)
    assert hub.choose() == ("A6000", 0.50), "the A6000 stays the default, spot first"
    with pytest.raises(RuntimeError):
        hub.choose(card="A6000", spot_only=True)


def test_shell_lines_keep_the_pid_of_the_command_itself():
    line = gpu.detached_line("serve_base", "vllm serve x --port 8000")
    assert "{ setsid nohup vllm serve x --port 8000 > logs/serve_base.log" in line
    assert "echo $! > logs/serve_base.pid; }" in line
    assert "'[v]llm serve'" in gpu.stop_line("[v]llm serve")
