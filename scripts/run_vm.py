"""scripts/run_vm.py: start the long run on the VM, watch it, bring its results home, delete the VM (D23).

  run_vm.py start [--window 60] [--train-min 100] [--in-flight 8]
  run_vm.py watch [--every-min 5]        copy results home every few minutes until the run ends; when every
                                         step is done, check the copy and delete the VM
  run_vm.py control [--end-hours 7.2] [--least-min 15]   extra runs after the main one, if time is left: the last
                                         answers of both models (amendment 7) and the untrained model with Qwen's
                                         other sampling setting (amendment 6)
  run_vm.py status                       one line: the step, the questions, the hours

The run itself is vm/chain.py on the VM. The laptop can go off while it works and `watch` picks up again. If
the laptop's address changes, `watch` opens the VM's SSH rule for the new one. Only the end needs the laptop:
the provider's key never leaves it, so only the laptop can delete the VM. Lines printed here are counts. The
results themselves hold model answers and stay in runs/ (git-ignored).
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_ctl  # noqa: E402
import stage1  # noqa: E402

from qrkit import config, gpu  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FIRST_ATTEMPT = config.RUNS / "vm" / "phase_b_failed" / "runs_eval" / "base_test"
LIVE = config.RUNS / "vm" / "live"
FINAL = config.RUNS / "vm" / "phase_c"
BRING = "runs/eval runs/checks runs/train runs/chain logs"
say = stage1.say


def plan(window: float, train_min: float, in_flight: int) -> dict:
    """The steps after the gates, in order, for vm/chain.py."""
    flight = f"--max-in-flight {in_flight}"
    py = "python vm/"
    return {"window_min": window, "train_min": train_min, "in_flight": in_flight, "steps": [
        {"name": "base_is_up", "kind": "run", "minutes": 1,
         "command": "curl -s -m 10 127.0.0.1:8000/v1/models | grep -q '\"id\":\"base\"'"},
        {"name": "test_base", "kind": "run", "venv": "serve", "log": "eval_base_test", "minutes": 240,
         "command": stage1.eval_line("base", "test", "runs/eval/base_test", window=window, extra=flight)},
        {"name": "stop_base", "kind": "run", "minutes": 3,
         "command": gpu.stop_line("[v]llm serve|[V]LLM::EngineCore")},
        {"name": "train", "kind": "run", "venv": "train", "log": "train_main", "minutes": train_min + 30,
         "command": f"{py}train_lora.py --base runs/models/base --data runs/data --out runs/train/main "
                    f"--box-min {train_min:g} --save-at 0.5"},
        {"name": "merge", "kind": "run", "venv": "train", "minutes": 30,
         "command": f"{py}export.py merge --adapter runs/train/main/final --out runs/models/trained"},
        {"name": "reference_trained", "kind": "run", "venv": "train", "minutes": 15,
         "command": f"{py}checks.py reference --model-dir runs/models/trained --name trained"},
        {"name": "serve_trained", "kind": "serve", "model": "trained", "venv": "serve", "minutes": 15,
         "command": "exec vllm serve runs/models/trained --served-model-name trained "
                    f"--gpu-memory-utilization 0.60 {gpu_ctl.SERVE_FLAGS}"},
        {"name": "parity_trained", "kind": "run", "venv": "serve", "minutes": 15,
         "command": f"{py}checks.py parity --name trained --served trained"},
        {"name": "test_trained", "kind": "run", "venv": "serve", "log": "eval_trained_test", "minutes": 240,
         "command": stage1.eval_line("trained", "test", "runs/eval/trained_test",
                                     extra=f"--same-as runs/eval/base_test {flight}")},
    ]}


def start(window: float, train_min: float, in_flight: int) -> None:
    ip = gpu_ctl.vm()["ip"]
    there = gpu.ssh(ip, f"cd {gpu.HOME} && ls runs/eval/base_test/launched.jsonl runs/chain/state.json 2>/dev/null",
                    check=False).stdout.split()
    if there:
        sys.exit(f"the VM already holds {there}: use `watch`, or restart vm/chain.py there by hand")
    stage = config.RUNS / "gpu" / f"push_{gpu_ctl.vm()['id']}"
    test = stage / "runs" / "eval" / "base_test"
    test.mkdir(parents=True, exist_ok=True)
    for name in ("results.jsonl", "launched.jsonl"):  # the two finished questions of the first attempt (amendment 2)
        shutil.copy2(FIRST_ATTEMPT / name, test / name)
    shutil.copytree(FIRST_ATTEMPT / "tokens", test / "tokens", dirs_exist_ok=True)
    (stage / "runs" / "chain").mkdir(parents=True, exist_ok=True)
    (stage / "runs" / "chain" / "plan.json").write_text(json.dumps(plan(window, train_min, in_flight), indent=1),
                                                        encoding="utf-8", newline="\n")
    gpu_ctl.push([Path("qrkit"), Path("vm")])
    gpu_ctl.push([Path("runs")], base=stage)
    pid = gpu.ssh(ip, gpu.detached_line("chain", "python3 -u vm/chain.py runs/chain/plan.json", None), timeout=60).stdout
    say(f"the run started on the VM, pid {pid.strip()}: {window:g} minutes of launches, {train_min:g} of training, "
        f"{in_flight} questions in flight")


def control_plan(latest_end: float, least_min: float, in_flight: int, end_hours: float = 7.2) -> dict:
    """The steps of vm/control.py. First the last answers of both models (amendment 7), which need the trained
    model's server while it is up. Then, if its 30 minutes are still left, the base test's questions again with
    the other sampling setting (amendment 6). Its 30 minutes count before 7.2 running hours, whatever this plan's end."""
    line = stage1.eval_line("base", "test", "runs/eval/base_general", extra=f"--same-as runs/eval/base_test --max-in-flight {in_flight}")
    line = line.replace("python vm/eval_run.py", "python vm/eval_general.py").replace("logs/serve_base.log", "logs/serve_base_again.log")
    last = "python vm/final_answers.py --run runs/eval/{m}_test --model {m} --out runs/eval/{m}_forced"
    return {"latest_end": latest_end, "least_minutes": least_min, "steps": [
        {"name": "last_trained", "kind": "run", "venv": "serve", "minutes": 15, "command": last.format(m="trained")},
        {"name": "stop_trained", "kind": "run", "minutes": 3, "command": gpu.stop_line("[v]llm serve|[V]LLM::EngineCore")},
        {"name": "serve_base_again", "kind": "serve", "model": "base", "venv": "serve", "minutes": 15,
         "command": f"exec vllm serve runs/models/base --served-model-name base --gpu-memory-utilization 0.60 {gpu_ctl.SERVE_FLAGS}"},
        {"name": "last_base", "kind": "run", "venv": "serve", "minutes": 15, "command": last.format(m="base")},
        {"name": "test_base_general", "kind": "run", "venv": "serve", "log": "eval_base_general", "minutes": 240, "needs_minutes": 30 + 60 * max(0.0, end_hours - 7.2),
         "command": f"timeout -k 20 {{seconds}} {line}; echo the control ended"},
    ]}


def control(end_hours: float, least_min: float, in_flight: int) -> None:
    latest = time.time() + (end_hours - gpu.running_hours()) * 3600
    stage = config.RUNS / "gpu" / f"push_{gpu_ctl.vm()['id']}_control"
    (stage / "runs" / "chain").mkdir(parents=True, exist_ok=True)
    (stage / "runs" / "chain" / "control_plan.json").write_text(json.dumps(control_plan(latest, least_min, in_flight, end_hours), indent=1),
                                                                encoding="utf-8", newline="\n")
    gpu_ctl.push([Path("vm/control.py"), Path("vm/eval_general.py"), Path("vm/final_answers.py")])  # the main run's code stays as it is
    gpu.ssh(gpu_ctl.vm()["ip"], "pkill -f '[v]m/control.py'; sleep 1", check=False)  # one that still waits with an older plan
    gpu_ctl.push([Path("runs")], base=stage)
    pid = gpu.ssh(gpu_ctl.vm()["ip"], gpu.detached_line("control", "python3 -u vm/control.py runs/chain/control_plan.json", None),
                  timeout=60).stdout
    say(f"the control waits on the VM, pid {pid.strip()}: it may run until {time.strftime('%H:%M', time.localtime(latest))}, "
        f"and is skipped with less than {least_min:g} minutes left")


def control_status(dest: Path) -> str:
    """The extra run's state from the copied files: "" when none was planned."""
    p = dest / "runs_chain" / "control.json"
    return json.loads(p.read_text(encoding="utf-8"))["status"] if p.exists() else ""


def local_name(member: str) -> str:
    """runs/eval/x on the VM is runs_eval/x here, the layout the judging and analysis scripts read."""
    return "runs_" + member[len("runs/"):] if member.startswith("runs/") else member


def unpack(data: bytes, dest: Path) -> int:
    """Extract the files of a tar stream under `dest`; returns how many. Links and odd paths are skipped."""
    n = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf:
            rel = Path(local_name(m.name))
            if not m.isfile() or rel.is_absolute() or ".." in rel.parts:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            with tf.extractfile(m) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out)
            part.replace(target)
            n += 1
    return n


def bring_home(ip: str, dest: Path, since: int = 0) -> tuple[int, int]:
    """Copy every result, log and check changed since `since` (the VM's clock), weights aside."""
    now = int(gpu.ssh(ip, "date +%s", timeout=60).stdout.strip())
    cmd = (f"cd {gpu.HOME} && tar czf - --newer-mtime=@{since} --exclude='*.safetensors' --exclude='*.pt' "
           f"--exclude='tokenizer*' {BRING} 2>/dev/null")
    r = subprocess.run(gpu._ssh_base(ip) + [cmd], capture_output=True, timeout=900)
    return unpack(r.stdout, dest), now


def lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def progress(dest: Path) -> str:
    """One line of counts from the copied files."""
    st = json.loads((dest / "runs_chain" / "state.json").read_text(encoding="utf-8")) if (
        dest / "runs_chain" / "state.json").exists() else {}
    out = [f"{st.get('status', '?')} {st.get('step', '')}".strip()]
    if control_status(dest):
        out.append(f"control {control_status(dest)}")
    for run in ("base_test", "trained_test", "base_general"):
        done, sent = lines(dest / "runs_eval" / run / "results.jsonl"), lines(dest / "runs_eval" / run / "launched.jsonl")
        if sent or done:
            answered = sum(r["end"] == "answered" for r in done)
            out.append(f"{run}: {len(done)} finished ({answered} answered) of {len(sent)} launched")
    updates = [e for e in lines(dest / "runs_train" / "main" / "log.jsonl") if e["event"] == "update"]
    if updates:
        u = updates[-1]
        out.append(f"update {u['update']} of {u['of']}, loss {u['loss']}, {u['tps']} tokens/s")
    return "; ".join(out)


def missing(dest: Path) -> list[str]:
    """What a complete copy would still need; [] only when both runs hold the same questions and training ended."""
    out = []
    base, trained = (lines(dest / "runs_eval" / r / "results.jsonl") for r in ("base_test", "trained_test"))
    want = {x["query_id"] for x in lines(dest / "runs_eval" / "base_test" / "launched.jsonl")}
    if not want or {r["query_id"] for r in base} != want:
        out.append(f"base results for {len(want)} launched questions, {len(base)} here")
    if {r["query_id"] for r in trained} != want:
        out.append(f"trained results for {len(want)} questions, {len(trained)} here")
    for run, rows in (("base_test", base), ("trained_test", trained)):
        gone = [r["query_id"] for r in rows if not (dest / "runs_eval" / run / "tokens" / f"{r['query_id']}.npy").exists()]
        if gone:
            out.append(f"{len(gone)} token files of {run}")
    if not any(e["event"] == "done" for e in lines(dest / "runs_train" / "main" / "log.jsonl")):
        out.append("the end of the training log")
    return out


def fetch_adapter(ip: str, dest: Path) -> None:
    """The final adapter (about half a GB), once, so the trained model can be rebuilt without training again."""
    target = dest / "runs_train" / "main" / "final" / "adapter_model.safetensors"
    remote = f"{gpu.HOME}/runs/train/main/final/adapter_model.safetensors"
    size = int(gpu.ssh(ip, f"stat -c %s {remote}", timeout=60).stdout.strip())
    if target.exists() and target.stat().st_size == size:
        return
    t0 = time.time()
    gpu.scp_from(ip, remote, target)
    if target.stat().st_size != size:
        raise RuntimeError(f"the adapter arrived as {target.stat().st_size} of {size} bytes")
    say(f"the final adapter is home: {size / 1e6:.0f} MB in {time.time() - t0:.0f} s")


def watch(every_min: float) -> int:
    hub, since_file = gpu.Cloud(), LIVE / "since.txt"
    LIVE.mkdir(parents=True, exist_ok=True)
    since = int(since_file.read_text()) if since_file.exists() else 0
    failures, adapter_home = 0, False
    while True:
        v = gpu_ctl.vm()
        try:
            n, now = bring_home(v["ip"], LIVE, since)
            since = now - 5
            since_file.write_text(str(since))
            failures = 0
        except (subprocess.SubprocessError, OSError, ValueError, tarfile.TarError) as exc:
            failures += 1
            say(f"copy failed ({type(exc).__name__}), try {failures}")
            if failures >= 2:
                if stage1.vm_gone():
                    gpu._log("delete", vm=v["id"], note="gone: stopped by the provider or by hand")
                    say(f"the provider no longer runs the VM; results up to the last copy are in {LIVE}")
                    return 3
                try:
                    say(f"SSH rule for this address: {hub.allow_me(v['id'])}")
                except Exception as net:  # noqa: BLE001  the laptop's own network is down; try again later
                    say(f"no address yet ({type(net).__name__})")
            time.sleep(60)
            continue
        say(progress(LIVE))
        st = json.loads((LIVE / "runs_chain" / "state.json").read_text(encoding="utf-8"))
        if st["status"] == "failed":
            print(st["error"], flush=True)
            say("a step failed; the VM is still up")
            return 2
        if st["steps"].get("merge", {}).get("ok") and not adapter_home:
            try:
                fetch_adapter(v["ip"], FINAL)
                adapter_home = True
            except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
                say(f"adapter: {type(exc).__name__}; trying again")
        if st["status"] == "done" and control_status(LIVE) not in ("waiting", "running"):
            bring_home(v["ip"], FINAL)
            lack = missing(FINAL)
            if lack or not adapter_home:
                say(f"not deleting the VM, the copy still needs: {lack or ['the adapter']}")
                time.sleep(60)
                continue
            s, d = hub.delete(v["id"])
            say(f"everything is home in {FINAL}; delete: HTTP {s} {d.get('message', '')}")
            return 0 if s == 200 else 4
        time.sleep(every_min * 60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("start", "watch", "status", "control"))
    ap.add_argument("--window", type=float, default=config.LAUNCH_WINDOW_S / 60)
    ap.add_argument("--train-min", type=float, default=config.TRAIN_BOX_S / 60)
    ap.add_argument("--in-flight", type=int, default=config.MAX_IN_FLIGHT)
    ap.add_argument("--every-min", type=float, default=5)
    ap.add_argument("--end-hours", type=float, default=7.2, help="control: the running hours at which it must have ended")
    ap.add_argument("--least-min", type=float, default=15, help="control: skip all of it with less time than this")
    a = ap.parse_args()
    if a.cmd == "start":
        start(a.window, a.train_min, a.in_flight)
    elif a.cmd == "control":
        control(a.end_hours, a.least_min, a.in_flight)
    elif a.cmd == "watch":
        sys.exit(watch(a.every_min))
    else:
        bring_home(gpu_ctl.vm()["ip"], LIVE)
        say(progress(LIVE))


if __name__ == "__main__":
    main()
