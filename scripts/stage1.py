"""scripts/stage1.py: the GPU work in resumable phases, driven from the laptop.

  stage1.py a [--from STEP]

Phase A: create the spot A6000 (D18), push code and data, install both environments while the models
download, export the base model, run the three gates (vLLM against transformers, dense search against
their logs, the prefix-cache replay), check the harness on the 3 smoke questions, run the base model on
the 60 dev questions and pull everything. The VM stays up for the next phase (a spot VM cannot hibernate;
the watchdog deletes it at the cap). Each finished step is recorded in runs/gpu/stage1_state.json, so a
rerun skips it. A failed step pulls the logs and stops with the VM still up, so I can look at it at once.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_ctl  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # Windows writes a redirected stdout as cp1252; remote logs hold progress bars
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from qrkit import config, gpu  # noqa: E402

STATE = config.RUNS / "gpu" / "stage1_state.json"
LOGS = Path("data/raw/or_evallogs/browsecomp_plus/OpenResearcher_30B_A3B")
PUSH_A = [Path("qrkit"), Path("vm"), Path("runs/data/train.npz"), Path("runs/data/held_out.npz"),
          Path("runs/data/selection.json"), Path("runs/data/snippet_cases.jsonl"), Path("runs/bcplus/eval_items.jsonl"),
          Path("data/raw/qwen35_4b_tok")] + [LOGS / f"node_0_shard_{i}.jsonl" for i in range(3)]


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}  ({gpu.running_hours():.2f} h)", flush=True)


def state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def mark(step: str, **info) -> None:
    s = state()
    s[step] = {"t": time.time(), **info}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1), encoding="utf-8")


class VmLost(RuntimeError):
    """The provider no longer runs our VM (a reclaimed spot card)."""


def vm_gone() -> bool:
    """True only when the provider itself says our VM is not active; an unreachable API is not evidence."""
    try:
        hub = gpu.Cloud()
        vid = gpu_ctl.vm()["id"]
        return vid not in {v.get("id") for v in hub.ours()} or hub.status(vid) not in ("ACTIVE", "BUILD", None)
    except Exception:  # noqa: BLE001  the laptop's own network may be down
        return False


def keep_home(ip: str, name: str, paths: tuple) -> None:
    """Copy what a long step has produced so far, so a reclaimed VM costs minutes, not the step."""
    dest = config.RUNS / "vm" / "keep" / name / time.strftime("%H%M%S")
    for r in paths:
        try:
            gpu.scp_from(ip, f"{gpu.HOME}/{r}", dest / Path(r).name)
        except Exception as exc:  # noqa: BLE001  not written yet, or a slow line; the next round tries again
            say(f"keep {r}: {type(exc).__name__}")


def remote(name: str, venv: str | None, command: str, timeout_min: float, poll_s: int = 10,
           keep: tuple = (), keep_min: float = 20) -> str:
    """Run COMMAND detached on the VM, wait for it to end, and return its log's tail; fail on a non-zero exit.
    With `keep`, those files come home every `keep_min` minutes. Three minutes without SSH asks the provider
    whether the VM still exists."""
    ip = gpu_ctl.vm()["ip"]
    full = f"{command}; echo EXIT=$?"
    gpu.ssh(ip, gpu.detached_line(name, f"bash -c {gpu_ctl.shlex.quote(full)}", venv), timeout=60, check=False)
    deadline = time.time() + timeout_min * 60
    silent, next_keep = 0, time.time() + keep_min * 60
    while time.time() < deadline:
        time.sleep(poll_s)
        try:
            alive = gpu.ssh(ip, f"kill -0 $(cat {gpu.HOME}/logs/{name}.pid) 2>/dev/null && echo yes || echo no",
                            check=False, timeout=60).stdout.strip()
        except subprocess.TimeoutExpired:
            alive = ""  # one slow SSH round trip is not a failed step
        if alive not in ("yes", "no"):
            silent += 1
            if silent >= 6 and vm_gone():
                gpu._log("delete", vm=gpu_ctl.vm()["id"], note="gone: reclaimed or stopped by the provider")
                raise VmLost(f"the provider no longer runs the VM; results so far are in runs/vm/keep/{name}")
            continue
        silent = 0
        if alive == "no":
            break
        if keep and time.time() >= next_keep:
            keep_home(ip, name, keep)
            next_keep = time.time() + keep_min * 60
    else:
        raise TimeoutError(f"{name} ran past {timeout_min} minutes")
    tail = gpu.ssh(ip, f"tail -n 25 {gpu.HOME}/logs/{name}.log", check=False, timeout=60).stdout
    if "EXIT=0" not in tail:
        raise RuntimeError(f"{name} failed:\n{tail}")
    return tail


def wait_served(name: str, timeout_min: float = 15) -> None:
    ip = gpu_ctl.vm()["ip"]
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        if name in gpu.served_models(ip, 8000):
            return
        time.sleep(20)
    tail = gpu.ssh(ip, f"tail -n 30 {gpu.HOME}/logs/serve_{name}.log", check=False).stdout
    raise TimeoutError(f"vLLM {name} did not come up:\n{tail}")


def pull(dest: str) -> None:
    ip = gpu_ctl.vm()["ip"]
    for remote_dir in ("runs/eval", "runs/checks", "runs/train", "logs"):
        try:
            gpu.scp_from(ip, f"{gpu.HOME}/{remote_dir}", config.RUNS / "vm" / dest / remote_dir.replace("/", "_"))
        except Exception as exc:  # noqa: BLE001  a folder that does not exist yet
            say(f"pull {remote_dir}: {exc}")


G = f"--corpus '{config.VM_CORPUS_GLOB}' --index '{config.VM_INDEX_GLOB}'"


def eval_line(model: str, split: str, out: str, *, window: float = 0.0, box: float | None = None,
              stop: float = 0.0, extra: str = "") -> str:
    """window: launch for that many minutes, then let every question finish (amendment 1). box: the old rule."""
    rule = f"--launch-min {window:g}" if window else (f"--box-min {box:g} --stop-launch-min {stop:g}" if box else "")
    return " ".join(x for x in (f"python vm/eval_run.py --model {model} --split {split} --out {out}", rule,
                                f"--server-log logs/serve_{model}.log", extra, G) if x)


def serve(name: str, model_dir: str) -> None:
    gpu_ctl.main_args(["serve", name, model_dir, "--frac", "0.60"])
    wait_served(name)


def phase_a_steps() -> list:
    return [
        ("up", lambda: gpu_ctl.main_args(["up", "--hours", "2.5"])),
        ("push", lambda: gpu_ctl.push(PUSH_A)),
        ("setup", lambda: remote("setup", None, "bash vm/setup.sh", 60)),
        ("export", lambda: remote("export", "train", "python vm/export.py base --out runs/models/base", 30)),
        ("reference", lambda: remote("reference", "train",
                                     "python vm/checks.py reference --model-dir runs/models/base --name base", 15)),
        ("serve_base", lambda: serve("base", "runs/models/base")),
        ("parity", lambda: remote("parity", "serve", "python vm/checks.py parity --name base --served base", 15)),
        ("retrieval", lambda: remote("retrieval", "serve", f"python vm/checks.py retrieval {G} --n 50", 30)),
        ("replay", lambda: remote("replay", "serve", "python vm/checks.py replay --served base --n 4", 30)),
        ("smoke", lambda: remote("eval_base_smoke", "serve", eval_line("base", "smoke", "runs/eval/base_smoke", box=25), 30)),
        ("dev_base", lambda: remote("eval_base_dev", "serve", eval_line("base", "dev", "runs/eval/base_dev", box=60), 70)),
        ("pull", lambda: pull("phase_a")),
    ]


# Phase G: a fresh VM up to the gates. Smoke and dev ran on Dec 9 and are not rerun (amendment 1), and the
# replay gate passed on both earlier VMs with these pinned versions. Training and merging, which the long run
# needs hours later, are tried here first on the longest trajectories, while the GPU is still free.
def phase_g_steps() -> list:
    steps = [x for x in phase_a_steps() if x[0] not in ("replay", "smoke", "dev_base", "pull")]
    at = [n for n, _ in steps].index("export") + 1
    return steps[:at] + [
        ("train_smoke", lambda: remote("train_smoke", "train",
                                       "python vm/train_lora.py --base runs/models/base --data runs/data "
                                       "--out runs/train/smoke --smoke --per-update 2 --max-updates 2 --box-min 15", 25)),
        ("merge_smoke", lambda: remote("merge_smoke", "train", "python vm/export.py merge --adapter "
                                       "runs/train/smoke/final --out runs/models/smoke", 20)),
    ] + steps[at:]


EVAL_KEEP = lambda out: (f"{out}/results.jsonl", f"{out}/launched.jsonl", f"{out}/window.json")  # noqa: E731


# Phase B: the base model on the sealed test split, on the server Phase G left running (amendment 1: launch for
# 80 minutes, N = launched, every launched question runs to its own limits).
def phase_b_steps() -> list:
    return [
        ("test_base", lambda: remote("eval_base_test", "serve", eval_line("base", "test", "runs/eval/base_test", window=80),
                                     155, keep=EVAL_KEEP("runs/eval/base_test"))),
        ("pull_b", lambda: pull("phase_b")),
    ]


def train_box_min() -> float:
    """The training box (amendment 1): min(135, 60 x (7.3 - h) - 125) minutes, h = running hours now, so the
    whole session ends near 7.3 running hours, about 3 USD in all (his Dec 10 budget)."""
    return min(135.0, 60 * (7.3 - gpu.running_hours()) - 125)


def train() -> str:
    box = train_box_min()
    if box < 45:
        raise RuntimeError(f"only {box:.0f} training minutes are left under the cap; stopping to report")
    say(f"training box {box:.1f} minutes")
    mark("train_box", minutes=round(box, 1), running_hours=round(gpu.running_hours(), 3))
    return remote("train_main", "train", f"python vm/train_lora.py --base runs/models/base --data runs/data "
                  f"--out runs/train/main --box-min {box:.1f} --save-at 0.5", box + 25,
                  keep=("runs/train/main/log.jsonl", "runs/train/main/latest"), keep_min=30)


def down_after_pull() -> None:
    """Delete the VM only once both test runs are on the laptop (the watchdog pulls and deletes otherwise)."""
    base = config.RUNS / "vm" / "phase_c" / "runs_eval"
    missing = [r for r in ("base_test", "trained_test")
               if not (base / r / "results.jsonl").exists() or (base / r / "results.jsonl").stat().st_size == 0]
    if missing:
        raise RuntimeError(f"not deleting the VM: no pulled results for {missing}")
    gpu_ctl.main_args(["down"])


# Phase C: train once, merge, check, serve, the trained model on exactly the base run's N test questions,
# pull everything, delete the VM.
def phase_c_steps() -> list:
    return [
        ("stop_base", lambda: gpu_ctl.main_args(["stop-all"])),
        ("train", train),
        ("merge", lambda: remote("merge", "train", "python vm/export.py merge --adapter runs/train/main/final "
                                 "--out runs/models/trained", 30)),
        ("reference_trained", lambda: remote("reference_trained", "train",
                                             "python vm/checks.py reference --model-dir runs/models/trained "
                                             "--name trained", 15)),
        ("serve_trained", lambda: serve("trained", "runs/models/trained")),
        ("parity_trained", lambda: remote("parity_trained", "serve",
                                          "python vm/checks.py parity --name trained --served trained", 15)),
        ("test_trained", lambda: remote("eval_trained_test", "serve",
                                        eval_line("trained", "test", "runs/eval/trained_test",
                                                  extra="--same-as runs/eval/base_test"), 180,
                                        keep=EVAL_KEEP("runs/eval/trained_test"))),
        ("pull_c", lambda: pull("phase_c")),
        ("down", down_after_pull),
    ]


PHASES = {"a": phase_a_steps, "g": phase_g_steps, "b": phase_b_steps, "c": phase_c_steps}


def run_steps(label: str, steps: list, start_from: str | None) -> None:
    done = state()
    started = start_from is None
    for name, fn in steps:
        started = started or name == start_from
        if not started or (name in done and name != start_from):
            continue
        say(f"step {name}")
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001  keep what the VM wrote, then report
            say(f"step {name} FAILED: {exc}")
            if gpu.STATE.exists():
                try:
                    pull(f"phase_{label}_failed")
                except (Exception, SystemExit) as pull_exc:  # noqa: BLE001  e.g. no address yet
                    say(f"pull after failure: {pull_exc}")
            say("the VM is still up; fix and rerun with --from the failed step, or `gpu_ctl.py down`")
            raise SystemExit(2) from exc
        if isinstance(out, str):
            print(out[-1500:], flush=True)
        mark(name)
    say(f"phase {label.upper()} done")


def main() -> None:
    global STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", help="letters of the phases to run in order, e.g. gbc on a fresh VM")
    ap.add_argument("--from", dest="start_from", default=None, help="rerun from this step of the first phase")
    ap.add_argument("--state", default=str(STATE), help="the steps-done file; a new VM starts a new one")
    a = ap.parse_args()
    STATE = Path(a.state)
    if not a.phases or any(c not in PHASES for c in a.phases):
        sys.exit("phases must be letters from: a g b c")
    for k, label in enumerate(a.phases):
        run_steps(label, PHASES[label](), a.start_from if k == 0 else None)


if __name__ == "__main__":
    main()
