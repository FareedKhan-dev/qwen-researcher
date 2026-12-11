"""tools/sim_window.py: how many test questions a launch window gives, and how long the run takes to empty.

The model of tools/sim_eval.py (step time 24 ms + 9.11e-5 ms per live token, fitted to the server's own log)
with the rules the test really runs under: launches stop after the window, every launched question runs to its
own limits, and running questions may hold 80% of the KV pool, the youngest waiting between turns (amendment 2).
Each question replays one of the seven finished base episodes (token counts only), drawn at random. The first
two questions are already finished and the next eight are launched at once.
"""
import glob
import json
import random
import statistics as st

POOL, PREFILL, TOOL_S, HEADROOM = 608_585, 8000.0, 1.0, 6000
CAP_TURN, CAP_Q = 4096, 32768


def episodes() -> list:
    seen, out = set(), []
    for p in sorted(glob.glob("runs/vm/night1/**/results.jsonl", recursive=True)) + [
            "runs/vm/phase_b_failed/runs_eval/base_test/results.jsonl"]:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["query_id"] in seen:
                continue
            seen.add(r["query_id"])
            kept = sum(t["tokens"] for t in r["turns"] if t["kind"] == "call")
            grow = max(0, r["prompt_tokens"] - 1000 - kept) / max(1, len(r["turns"]))
            turns, gen = [], 0
            for t in r["turns"]:
                spend = min(t["tokens"], CAP_TURN) * min(max(1, t["tries"]), 2)
                if gen + spend >= CAP_Q:
                    turns.append((max(1, CAP_Q - gen), grow))
                    break
                turns.append((max(1, spend), grow))
                gen += spend
            out.append(turns)
    return out


def simulate(eps, seed: int, window_min: float, in_flight: int, n_fixed: int = 0, scale: float = 1.0):
    """Returns (questions launched here, minutes until the last one ends, share of turns that waited)."""
    rng = random.Random(seed)
    t, launched, active, waits, turns_run = 0.0, 0, [], 0, 0
    cap = 0.8 * POOL
    while True:
        live = sum(q["ctx"] for q in active)
        more = launched < n_fixed if n_fixed else (t < window_min * 60 or launched < 8)
        while more and len(active) < in_flight and (not active or live + HEADROOM <= 0.9 * POOL):
            ep = [(max(1, int(a * scale)), g) for a, g in rng.choice(eps)]
            active.append({"turns": ep, "i": 0, "left": ep[0][0], "ctx": 1000.0, "state": "run", "until": 0.0})
            launched += 1
            live += 1000
            more = launched < n_fixed if n_fixed else (t < window_min * 60 or launched < 8)
        if not active:
            return launched, t / 60, waits / max(1, turns_run)
        total, inside = 0.0, set()
        for k, q in enumerate(active):
            need = q["ctx"] + HEADROOM
            if not inside or total + need <= cap:
                total += need
                inside.add(k)
        for k, q in enumerate(active):
            if q["state"] == "tool" and q["until"] <= t:
                q["state"] = "run" if k in inside else "wait"
                waits += q["state"] == "wait"
                turns_run += 1
            elif q["state"] == "wait" and k in inside:
                q["state"] = "run"
                t += q["ctx"] / PREFILL  # read back in
        run = [q for q in active if q["state"] == "run"]
        if not run:
            nxt = [q["until"] for q in active if q["state"] == "tool"]
            t = max(t + 0.05, min(nxt)) if nxt else t + 0.05
            continue
        dt = (24 + 9.11e-5 * sum(q["ctx"] for q in run)) / 1000
        k = max(1, min(int(min(q["left"] for q in run)), 40))
        t += dt * k
        for q in run:
            q["left"] -= k
            q["ctx"] += k
            if q["left"] <= 0:
                q["i"] += 1
                if q["i"] >= len(q["turns"]):
                    q["state"] = "end"
                else:
                    add = q["turns"][q["i"] - 1][1]
                    q["left"], q["ctx"] = q["turns"][q["i"]][0], q["ctx"] + add
                    q["state"], q["until"] = "tool", t + TOOL_S + add / PREFILL
                    t += add / PREFILL  # the new page is read on the same GPU
        active = [q for q in active if q["state"] != "end" and q["ctx"] < 131072]


if __name__ == "__main__":
    eps = episodes()
    print(f"{len(eps)} episodes, mean {st.mean(sum(a for a, _ in e) for e in eps):,.0f} generated tokens after the caps")
    print("  window  in flight   N (with the 2 done)   minutes to the end   turns that waited   same N again, half the tokens")
    for window in (50, 60, 70):
        for fl in (8, 10, 12):
            rs = [simulate(eps, s, window, fl) for s in range(16)]
            n = sorted(r[0] + 2 for r in rs)
            half = st.mean(simulate(eps, s, 0, fl, n_fixed=round(st.mean(n)), scale=0.5)[1] for s in range(6))
            print(f"  {window:>6}  {fl:>9}   {st.mean(n):>5.0f} ({n[2]} to {n[-3]})        {st.mean(r[1] for r in rs):>12.0f}"
                  f"   {st.mean(r[2] for r in rs):>17.0%}   {half:>12.0f}")
