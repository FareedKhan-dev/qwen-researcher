"""scripts/run_more.py: the third session of the second harness (D38): amendment 8's untrained system on more fresh questions.

  run_more.py plan                               write runs/chain/plan_more.json, the plan amendment 9 hashes
  run_more.py go [--wait-min 0] [--hours 3.0]    rent an A6000 spot, push code and data, start the chain. Refused unless
                                                 amendment 9 matches its seal and names this plan's sha256
  run_more.py watch [--every-min 2]              copy results home and print counts; returns 5 when the VM waits for labels
  run_more.py status                             one copy, one line of counts
  run_more.py verdicts                           send the judges' labels (runs/judge/more.json)
  run_more.py end                                copy everything, check it, delete the VM

The chain: both environments and the downloads, the harness's tests, the base model's export and its server, then base_more:
amendment 8's base_fresh system on the test split's sealed order from its 93rd question on, at most 12 in flight, with no
launch in the last 28 minutes of the run, which ends 35 minutes before the running-hour cap. Then the laptop grades the run
with both judges (scripts/judge_runs.py more ... --reference), `verdicts` sends the labels, and the VM computes amendment 9's
verdict (scripts/analyze_more.py), at the latest 17 minutes before the cap, two minutes before the watchdog's margin. Lines
printed here are counts. The results hold model answers and stay in runs/ (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_ctl  # noqa: E402
import run_reading  # noqa: E402
import run_vm  # noqa: E402
import stage1  # noqa: E402

from qrkit import config, gpu  # noqa: E402

HOME = config.RUNS / "vm" / "reading3"
FRESH = config.RUNS / "vm" / "reading2" / "runs_eval" / "base_fresh"
PLAN = config.RUNS / "chain" / "plan_more.json"
AMENDMENT = config.ROOT / "notes" / "hypotheses_amendment9.md"
SEAL = config.ROOT / "notes" / "hypotheses_amendment9.sha256"
JUDGED = config.RUNS / "judge" / "more.json"
SKIP, IN_FLIGHT, TAIL_MIN = 92, 12, 28  # amendment 9: from the test split's 93rd question, as base_fresh, no launch in the run's last 28 minutes
RUN_MARGIN, VERDICT_MARGIN = run_reading.RUN_MARGIN, run_reading.VERDICT_MARGIN
say = stage1.say


def plan() -> dict:
    """Every step from a bare machine to amendment 9's verdict."""
    run = lambda name, venv, minutes, command: {"name": name, "kind": "run", "venv": venv, "minutes": minutes, "command": command}  # noqa: E731
    tests = ("~/.local/bin/uv pip install --python ~/venv-serve/bin/python pytest pyflakes > logs/pytest_install.log 2>&1; "
             "python -m pyflakes qrkit vm scripts tests > logs/pyflakes.log 2>&1; "
             "python -m pytest -q -p no:cacheprovider tests/test_reading.py tests/test_eval_reading.py tests/test_fresh.py "
             "tests/test_more.py tests/test_gpu.py::test_check_hours_refuses_past_the_cap")
    base_more = (f"s=$(( $(cat runs/chain/end_at.txt) - {RUN_MARGIN * 60} - $(date +%s) )); "
                 f"[ $s -gt {(TAIL_MIN + 10) * 60} ] || {{ echo only $s seconds left; exit 1; }}; "
                 f"w=$(( ($s - {TAIL_MIN * 60}) / 60 )); echo launch window $w minutes, the run ends after $s seconds; "
                 f"timeout -k 30 $s python vm/eval_reading.py --model base --split test --skip {SKIP} --launch-min $w "
                 f"--max-in-flight {IN_FLIGHT} --set last_step=top3 {run_reading.CHOICES} --out runs/eval/base_more {run_reading.G}")
    verdicts = run_reading.timed("bash -c 'until [ -s runs/judge/more.json ]; do sleep 5; done'", least_min=1, margin_min=VERDICT_MARGIN)
    verdicts += (" && python scripts/analyze_more.py --judge runs/judge/more.json --run runs/eval/base_more "
                 "--fresh-judge runs/judge/fresh.json --fresh-run runs/eval/base_fresh --out runs/eval/more_analysis.json")
    return {"skip": SKIP, "max_in_flight": IN_FLIGHT, "tail_min": TAIL_MIN, "run_margin_min": RUN_MARGIN, "verdict_margin_min": VERDICT_MARGIN, "steps": [
        {"name": "setup", "kind": "run", "minutes": 30, "command": "bash vm/setup.sh"},
        run("tests", "serve", 10, tests),
        run("export", "train", 15, "python vm/export.py base --out runs/models/base"),
        run_reading.serve("base"),
        run("base_more", "serve", 240, f"{base_more}; test -s runs/eval/base_more/results.jsonl"),
        run("verdicts", "serve", 240, verdicts),
    ]}


def go(wait_min: float, hours: float) -> None:
    if hashlib.sha256(AMENDMENT.read_bytes()).hexdigest() != SEAL.read_text(encoding="utf-8").split()[0]:
        sys.exit("amendment 9 does not match its seal: nothing rented")
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() not in AMENDMENT.read_text(encoding="utf-8"):
        sys.exit("amendment 9 does not name the plan's sha256: nothing rented")
    if json.loads(PLAN.read_text(encoding="utf-8")) != plan():
        sys.exit("the plan on disk is not this script's plan: nothing rented")
    gpu_ctl.main_args(["up", "--hours", str(hours), "--wait-min", str(wait_min), "--card", "A6000", "--spot-only"])  # his yes: an A6000 spot
    end_at = int(time.time() + (config.VM_HARD_STOP_HOURS - gpu.running_hours()) * 3600)  # the moment the running hours reach the cap
    stage = config.RUNS / "gpu" / f"push_{gpu_ctl.vm()['id']}"
    for test in ("reader_test", "planner_test"):
        (stage / "runs" / "eval" / test).mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_reading.DEC10 / test / "choice_base.json", stage / "runs" / "eval" / test / "choice_base.json")
    (stage / "runs" / "eval" / "base_fresh").mkdir(parents=True, exist_ok=True)
    for name in ("launched.jsonl", "settings.json"):  # amendment 8's run: its questions (no overlap) and its settings (the same)
        shutil.copy2(FRESH / name, stage / "runs" / "eval" / "base_fresh" / name)
    (stage / "runs" / "judge").mkdir(parents=True, exist_ok=True)
    shutil.copy2(config.RUNS / "judge" / "fresh.json", stage / "runs" / "judge" / "fresh.json")
    (stage / "runs" / "chain").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PLAN, stage / "runs" / "chain" / "plan.json")
    (stage / "runs" / "chain" / "end_at.txt").write_text(f"{end_at}\n", encoding="utf-8", newline="\n")
    gpu_ctl.push([Path("qrkit"), Path("vm"), Path("scripts"), Path("tests"), Path("runs/bcplus/eval_items.jsonl"),
                  Path("runs/data/word_counts.json.gz"), Path("runs/data/held_out.npz"), Path("data/raw/qwen35_4b_tok")])
    gpu_ctl.push([Path("runs")], base=stage)
    pid = gpu.ssh(gpu_ctl.vm()["ip"], gpu.detached_line("chain", "python3 -u vm/chain.py runs/chain/plan.json", None), timeout=60).stdout
    say(f"the chain runs on the VM, pid {pid.strip()}; every model run ends by {time.strftime('%H:%M', time.localtime(end_at - RUN_MARGIN * 60))}")


def verdicts() -> None:
    """Send the judges' labels of base_more, so the VM computes amendment 9's verdict (ids and labels only)."""
    rows = json.loads(JUDGED.read_text(encoding="utf-8"))["rows"]
    systems = Counter(r["system"] for r in rows)
    if not systems.get("base_more") or not systems.get("reference"):
        sys.exit(f"the labels miss a system: {dict(systems)}")
    stage = config.RUNS / "gpu" / f"verdicts_{gpu_ctl.vm()['id']}"
    (stage / "runs" / "judge").mkdir(parents=True, exist_ok=True)
    shutil.copy2(JUDGED, stage / "runs" / "judge" / "more.json")
    gpu_ctl.push([Path("runs/judge/more.json")], base=stage)
    say(f"the VM has the labels: {dict(systems)}")


def watch(every_min: float) -> int:
    since, failures = 0, 0
    while True:
        try:
            _, now = run_vm.bring_home(gpu_ctl.vm()["ip"], HOME, since)
            since, failures = now - 5, 0
            say(run_reading.counts(HOME))
            st = json.loads((HOME / "runs_chain" / "state.json").read_text(encoding="utf-8"))
            if st["status"] in ("done", "failed"):
                if st["status"] == "failed":
                    print(st["error"][-2500:], flush=True)
                say(f"the chain is {st['status']}; the VM is still up")
                return 0 if st["status"] == "done" else 2
            if st.get("step") == "verdicts" and not (config.RUNS / "gpu" / f"verdicts_{gpu_ctl.vm()['id']}").exists():
                say("base_more is done: grade it with judge_runs.py more, then `verdicts`")
                return 5
        except Exception as exc:  # noqa: BLE001  a slow line, a new address, or the VM is gone
            failures += 1
            say(f"copy failed ({type(exc).__name__}), try {failures}")
            if failures >= 3:
                if stage1.vm_gone():
                    gpu._log("delete", vm=gpu_ctl.vm()["id"], note="gone: stopped by the provider or by hand")
                    say("the provider no longer runs the VM")
                    return 3
                try:
                    say(f"SSH rule for this address: {gpu.Cloud().allow_me(gpu_ctl.vm()['id'])}")
                except Exception as net:  # noqa: BLE001  the laptop's own network is down
                    say(f"no address yet ({type(net).__name__})")
        time.sleep(every_min * 60)


def end() -> None:
    """Delete only after a full copy whose results match the VM's, file by file."""
    ip = gpu_ctl.vm()["ip"]
    run_vm.bring_home(ip, HOME, 0)
    there = gpu.ssh(ip, f"cd {gpu.HOME} && wc -l runs/eval/*/results.jsonl | grep -v total", check=False, timeout=60).stdout.split("\n")
    for line in filter(None, (x.strip() for x in there)):
        n, name = line.split()
        here = len(run_vm.lines(HOME / "runs_eval" / Path(name).parent.name / "results.jsonl"))
        if here != int(n):
            sys.exit(f"not deleting the VM: {name} has {n} rows there and {here} here")
    s, d = gpu.Cloud().delete(gpu_ctl.vm()["id"])
    say(f"everything is in {HOME}; delete: HTTP {s} {d.get('message', '')}; {gpu.spent():.2f} USD in all")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "go", "watch", "status", "verdicts", "end"))
    ap.add_argument("--wait-min", type=float, default=0)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--every-min", type=float, default=2)
    a = ap.parse_args()
    if a.cmd == "plan":
        PLAN.parent.mkdir(parents=True, exist_ok=True)
        PLAN.write_text(json.dumps(plan(), indent=1) + "\n", encoding="utf-8", newline="\n")
        say(f"wrote {PLAN.relative_to(config.ROOT).as_posix()}, sha256 {hashlib.sha256(PLAN.read_bytes()).hexdigest()}")
    elif a.cmd == "go":
        go(a.wait_min, a.hours)
    elif a.cmd == "watch":
        sys.exit(watch(a.every_min))
    elif a.cmd == "status":
        run_vm.bring_home(gpu_ctl.vm()["ip"], HOME, 0)
        say(run_reading.counts(HOME))
    elif a.cmd == "verdicts":
        verdicts()
    else:
        end()


if __name__ == "__main__":
    main()
