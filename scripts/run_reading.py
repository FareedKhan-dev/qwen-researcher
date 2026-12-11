"""scripts/run_reading.py: the second session of the second harness (D36), driven by the VM itself.

  run_reading.py go [--wait-min 0] [--hours 3.5] [--card L40]   rent the card (an L40 spot, D36), push code, data and adapter, start the chain
  run_reading.py watch [--every-min 2]              copy results home and print counts until the chain ends
  run_reading.py status                             one copy, one line of counts
  run_reading.py gate                               once amendment 8 is sealed: send the VM the last step it names
  run_reading.py verdicts                           send the judges' labels (runs/judge/fresh.json) for the last step
  run_reading.py end                                copy everything, check it, delete the VM

The chain: both environments and the downloads, the harness's tests, the base model's export, the merge of our trained
adapter and the base model's server. Then the lab: two drafts of each last step (notes, top3, tournament) on every question
of the Dec 10 run that the searcher left to the writer. The chain then waits. On the laptop, scripts/decide_last.py grades
the drafts and applies the rule of D36, amendment 8 is written with the chosen last step and sealed, and `gate` sends that
step to the VM. Only then do fresh questions run: the untrained model on the test split from its 35th question on, for a
50-minute launch window (base_fresh), then the trained model as the searcher on the questions base_fresh finished, from the
same first notes (trained_fresh), and, if time is left, the three last steps on the fresh questions (lab_fresh, exploratory).
Every model run ends 35 minutes before the running-hour cap. Then the laptop grades both runs (scripts/judge_runs.py),
`verdicts` sends the labels, and the VM computes amendment 8's verdicts (scripts/analyze_fresh.py), at the latest 17 minutes
before the cap, two minutes before the watchdog's margin. Lines printed here are counts. The results hold model answers and
stay in runs/ (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_ctl  # noqa: E402
import run_vm  # noqa: E402
import stage1  # noqa: E402

from qrkit import config, gpu, reading  # noqa: E402

HOME = config.RUNS / "vm" / "reading2"
DEC10 = config.RUNS / "vm" / "reading" / "runs_eval"
ADAPTER = config.RUNS / "vm" / "phase_c" / "runs_train" / "main" / "final"
DECISION = config.ROOT / "notes" / "last_step_decision.json"
AMENDMENT = config.ROOT / "notes" / "hypotheses_amendment8.md"
SEAL = config.ROOT / "notes" / "hypotheses_amendment8.sha256"
G = stage1.G
FLAGS = ("--host 127.0.0.1 --port 8000 --max-model-len 65536 --max-num-seqs 64 --enable-prefix-caching --enable-prompt-tokens-details "
         "--generation-config vllm --seed 0 --dtype bfloat16")
CHOICES = "--choice runs/eval/reader_test/choice_base.json --choice runs/eval/planner_test/choice_base.json"
LAUNCH_MIN, BOX_MIN = 50, 80  # amendment 8: base_fresh's launch window and its stop, in minutes after it starts
RUN_MARGIN, VERDICT_MARGIN = 35, 17  # minutes before the cap: the end of every model run, the end of the verdicts' wait
JUDGED = config.RUNS / "judge" / "fresh.json"
say = stage1.say


def serve(model: str) -> dict:
    return {"name": f"serve_{model}", "kind": "serve", "model": model, "venv": "serve", "minutes": 15,
            "command": f"exec vllm serve runs/models/{model} --served-model-name {model} --gpu-memory-utilization 0.60 {FLAGS}"}


def timed(command: str, most_min: float | None = None, least_min: float = 10, skip_ok: bool = False, margin_min: float = RUN_MARGIN) -> str:
    """COMMAND under `timeout`, ending `margin_min` before the cap (runs/chain/end_at.txt holds the cap's moment) and after
    at most `most_min`. With less than `least_min` left it does not start: a failed step, or with skip_ok a skipped one."""
    cap = f"; [ $s -gt {int(most_min * 60)} ] && s={int(most_min * 60)}" if most_min else ""
    short = "exit 0" if skip_ok else "exit 1"
    return (f"s=$(( $(cat runs/chain/end_at.txt) - {int(margin_min * 60)} - $(date +%s) )){cap}; "
            f"[ $s -gt {int(least_min * 60)} ] || {{ echo only $s seconds left; {short}; }}; timeout -k 30 $s {command}")


def plan(adapter_bytes: int) -> dict:
    """Every step from a bare machine to the last answer of the fresh test."""
    weights = "runs/train/main/final/adapter_model.safetensors"
    step = "$(cat runs/chain/last_step.txt)"
    run = lambda name, venv, minutes, command: {"name": name, "kind": "run", "venv": venv, "minutes": minutes, "command": command}  # noqa: E731
    tests = ("~/.local/bin/uv pip install --python ~/venv-serve/bin/python pytest pyflakes > logs/pytest_install.log 2>&1; "
             "python -m pyflakes qrkit vm scripts tests > logs/pyflakes.log 2>&1; "
             "python -m pytest -q -p no:cacheprovider tests/test_reading.py tests/test_eval_reading.py "
             "tests/test_fresh.py tests/test_gpu.py::test_check_hours_refuses_past_the_cap")
    base_fresh = timed(f"python vm/eval_reading.py --model base --split test --skip 34 --launch-min {LAUNCH_MIN} --max-in-flight 12 "
                       f"--set last_step={step} {CHOICES} --out runs/eval/base_fresh {G}", most_min=BOX_MIN)
    # questions in flight: the searcher's KV cache over 19,000 tokens (a context averages about 15,000 over a question's life), 4 to 10
    flight = ("kv=$(grep -ho 'GPU KV cache size: [0-9,]*' logs/serve_searcher.log | tail -1 | tr -dc 0-9); f=$(( ${kv:-0} / 19000 )); "
              "[ $f -gt 10 ] && f=10; [ $f -lt 4 ] && f=4; echo questions in flight: $f; ")
    trained_fresh = flight + timed(f"python vm/eval_reading.py --model trained --port 8001 --reader-model base --reader-port 8000 "
                          f"--ids runs/eval/base_fresh/launched.jsonl --finished --notes-from runs/eval/base_fresh --max-in-flight $f "
                          f"--set last_step={step} {CHOICES} --out runs/eval/trained_fresh {G}")
    lab_fresh = timed("python vm/writer_lab.py --run runs/eval/base_fresh --model base --out runs/eval/lab_fresh "
                      "--ways writer,top3,duel --only-writer --drafts 1 --workers 32", least_min=12, skip_ok=True)
    verdicts = timed("bash -c 'until [ -s runs/judge/fresh.json ]; do sleep 5; done'", least_min=1, margin_min=VERDICT_MARGIN)
    verdicts += (" && python scripts/analyze_fresh.py --judge runs/judge/fresh.json --sealed runs/judge/test.json "
                 "--base runs/eval/base_fresh --trained runs/eval/trained_fresh --out runs/eval/fresh_analysis.json")
    return {"launch_min": LAUNCH_MIN, "box_min": BOX_MIN, "run_margin_min": RUN_MARGIN, "verdict_margin_min": VERDICT_MARGIN, "steps": [
        {"name": "setup", "kind": "run", "minutes": 30, "command": "bash vm/setup.sh"},
        run("tests", "serve", 10, tests),
        run("export", "train", 15, "python vm/export.py base --out runs/models/base"),
        {"name": "adapter", "kind": "run", "minutes": 25,
         "command": f"until [ \"$(stat -c %s {weights} 2>/dev/null)\" = {adapter_bytes} ]; do sleep 3; done"},
        run("merge", "train", 15, "python vm/export.py merge --adapter runs/train/main/final --out runs/models/trained"),
        serve("base"),
        run("lab", "serve", 40, "python vm/writer_lab.py --run runs/eval/base_reading --model base --out runs/eval/lab_last "
                                "--ways writer,top3,duel --only-writer --drafts 2 --workers 32"),
        {"name": "gate", "kind": "run", "minutes": 60,
         "command": "until grep -qxE 'notes|top3|tournament' runs/chain/last_step.txt 2>/dev/null; do sleep 5; done; cat runs/chain/last_step.txt"},
        run("base_fresh", "serve", BOX_MIN + 5, f"{base_fresh}; test -s runs/eval/base_fresh/results.jsonl"),
        {"name": "stop_base", "kind": "run", "minutes": 3, "command": gpu.stop_line("[v]llm serve|[V]LLM::EngineCore")},
        run("serve_two", "serve", 15, "bash vm/serve_two.sh"),
        run("trained_fresh", "serve", 240, f"{trained_fresh}; test -s runs/eval/trained_fresh/results.jsonl"),
        run("lab_fresh", "serve", 240, f"{lab_fresh}; true"),
        run("verdicts", "serve", 240, verdicts),
    ]}


def stage_runs(stage: Path) -> None:
    """Yesterday's run for the lab and the two choices of the reader's and the planner's tests, where the VM expects them."""
    shutil.copytree(DEC10 / "base_reading", stage / "runs" / "eval" / "base_reading", dirs_exist_ok=True)
    for test in ("reader_test", "planner_test"):
        (stage / "runs" / "eval" / test).mkdir(parents=True, exist_ok=True)
        shutil.copy2(DEC10 / test / "choice_base.json", stage / "runs" / "eval" / test / "choice_base.json")


def push_adapter() -> None:
    """Half a gigabyte, sent while the VM installs. It arrives under another name, so the chain never reads half a file."""
    ip, t0, remote = gpu_ctl.vm()["ip"], time.time(), f"{gpu.HOME}/runs/train/main/final"
    gpu.ssh(ip, f"mkdir -p {remote}")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        gpu.scp_to(ip, ADAPTER / name, f"{remote}/{name}.part")
        gpu.ssh(ip, f"mv {remote}/{name}.part {remote}/{name}")
    say(f"the adapter is on the VM after {time.time() - t0:.0f} s")


def go(wait_min: float, hours: float, card: str) -> None:
    gpu_ctl.main_args(["up", "--hours", str(hours), "--wait-min", str(wait_min), "--card", card, "--spot-only"])  # his call: a spot card
    end_at = int(time.time() + (config.VM_HARD_STOP_HOURS - gpu.running_hours()) * 3600)  # the moment the running hours reach the cap
    stage = config.RUNS / "gpu" / f"push_{gpu_ctl.vm()['id']}"
    stage_runs(stage)
    for rel, text in (("runs/chain/plan.json", json.dumps(plan((ADAPTER / "adapter_model.safetensors").stat().st_size), indent=1)),
                      ("runs/chain/end_at.txt", f"{end_at}\n")):
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        (stage / rel).write_text(text, encoding="utf-8", newline="\n")
    gpu_ctl.push([Path("qrkit"), Path("vm"), Path("scripts"), Path("tests"), Path("runs/bcplus/eval_items.jsonl"),
                  Path("runs/data/word_counts.json.gz"), Path("runs/data/held_out.npz"), Path("runs/judge/test.json"), Path("data/raw/qwen35_4b_tok")])
    gpu_ctl.push([Path("runs")], base=stage)
    pid = gpu.ssh(gpu_ctl.vm()["ip"], gpu.detached_line("chain", "python3 -u vm/chain.py runs/chain/plan.json", None), timeout=60).stdout
    say(f"the chain runs on the VM, pid {pid.strip()}; every model run ends by {time.strftime('%H:%M', time.localtime(end_at - RUN_MARGIN * 60))}")
    sender = threading.Thread(target=push_adapter)
    sender.start()
    sender.join()


def gate() -> None:
    """Send the VM the last step, which starts the fresh test. Refused unless amendment 8 matches its seal and names that step."""
    step = json.loads(DECISION.read_text(encoding="utf-8"))["last_step"]
    sealed = SEAL.read_text(encoding="utf-8").split()[0]
    text = AMENDMENT.read_bytes()
    if hashlib.sha256(text).hexdigest() != sealed:
        sys.exit("amendment 8 does not match its seal: nothing sent")
    if f"`{step}`" not in text.decode("utf-8") or step not in reading.LAST_STEPS:
        sys.exit(f"amendment 8 does not name the last step {step}: nothing sent")
    stage = config.RUNS / "gpu" / f"gate_{gpu_ctl.vm()['id']}"
    (stage / "runs" / "chain").mkdir(parents=True, exist_ok=True)
    (stage / "runs" / "chain" / "last_step.txt").write_text(step + "\n", encoding="utf-8", newline="\n")
    gpu_ctl.push([Path("runs/chain/last_step.txt")], base=stage)
    say(f"the VM has the last step {step}: the fresh test starts")


def verdicts() -> None:
    """Send the judges' labels of both fresh runs, so the VM computes amendment 8's verdicts (ids and labels only)."""
    rows = json.loads(JUDGED.read_text(encoding="utf-8"))["rows"]
    systems = Counter(r["system"] for r in rows)
    if not systems.get("base_fresh") or not systems.get("trained_fresh"):
        sys.exit(f"the labels miss a fresh run: {dict(systems)}")
    stage = config.RUNS / "gpu" / f"verdicts_{gpu_ctl.vm()['id']}"
    (stage / "runs" / "judge").mkdir(parents=True, exist_ok=True)
    shutil.copy2(JUDGED, stage / "runs" / "judge" / "fresh.json")
    gpu_ctl.push([Path("runs/judge/fresh.json")], base=stage)
    say(f"the VM has the labels: {dict(systems)}")


def counts(dest: Path) -> str:
    """One line from the copied files: the step, and for each run how many finished and how they ended."""
    st = json.loads((dest / "runs_chain" / "state.json").read_text(encoding="utf-8")) if (dest / "runs_chain" / "state.json").exists() else {}
    out = [f"{st.get('status', '?')} {st.get('step', '')}".strip()]
    for p in sorted((dest / "runs_eval").glob("*/results.jsonl")) if (dest / "runs_eval").exists() else []:
        rows, sent = run_vm.lines(p), run_vm.lines(p.parent / "launched.jsonl")
        if p.parent.name in ("base_reading",):
            continue
        if not sent:  # a lab: rows only
            out.append(f"{p.parent.name}: {len(rows)} rows")
            continue
        out.append(f"{p.parent.name}: {len(rows)} of {len(sent)} done, by {dict(Counter(r.get('by') or 'nobody' for r in rows))}, "
                   f"gold noted {sum(bool(r.get('gold_noted')) for r in rows)}")
    return "; ".join(out)


def watch(every_min: float) -> int:
    since, failures = 0, 0
    while True:
        try:
            _, now = run_vm.bring_home(gpu_ctl.vm()["ip"], HOME, since)
            since, failures = now - 5, 0
            say(counts(HOME))
            st = json.loads((HOME / "runs_chain" / "state.json").read_text(encoding="utf-8"))
            if st["status"] in ("done", "failed"):
                if st["status"] == "failed":
                    print(st["error"][-2500:], flush=True)
                say(f"the chain is {st['status']}; the VM is still up")
                return 0 if st["status"] == "done" else 2
            if st.get("step") == "gate" and not (config.RUNS / "gpu" / f"gate_{gpu_ctl.vm()['id']}").exists():
                say("the lab is done and the VM waits for the last step: run decide_last.py, seal amendment 8, then `gate`")
                return 4
            if st.get("step") in ("lab_fresh", "verdicts") and not (config.RUNS / "gpu" / f"verdicts_{gpu_ctl.vm()['id']}").exists():
                say("both fresh runs are done: grade them with judge_runs.py fresh, then `verdicts`")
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
    ap.add_argument("cmd", choices=("go", "watch", "status", "gate", "verdicts", "end"))
    ap.add_argument("--wait-min", type=float, default=0)
    ap.add_argument("--hours", type=float, default=3.5)
    ap.add_argument("--card", default="L40", choices=sorted(gpu.CARDS))
    ap.add_argument("--every-min", type=float, default=2)
    a = ap.parse_args()
    if a.cmd == "go":
        go(a.wait_min, a.hours, a.card)
    elif a.cmd == "watch":
        sys.exit(watch(a.every_min))
    elif a.cmd == "status":
        run_vm.bring_home(gpu_ctl.vm()["ip"], HOME, 0)
        say(counts(HOME))
    elif a.cmd == "gate":
        gate()
    elif a.cmd == "verdicts":
        verdicts()
    else:
        end()


if __name__ == "__main__":
    main()
