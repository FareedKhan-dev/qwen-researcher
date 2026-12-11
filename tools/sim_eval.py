"""tools/sim_eval.py: how many questions an eval box finishes, from last night's measured server speed.

Step time (ms) = 24 + 9.11e-5 x live tokens, fitted to vLLM's own throughput lines on Dec 9 (10 sequences:
250 tokens/s at 25% of a 641K-token pool, 128 at 90%). Each question replays one of the five real base-model
episodes (per-turn tokens, context growth), drawn at random. Prefill of new tool text at 8K tokens/s, 1 s
per tool call. Prints N and the peak pool use for each protocol.
"""
import json, random
POOL = 641_000
def episodes():
    out = []
    for s in ("base_smoke", "base_dev"):
        for l in open(f"runs/vm/night1/runs_eval/{s}/results.jsonl", encoding="utf-8"):
            r = json.loads(l)
            n = len(r["turns"]); grow = max(0, r["prompt_tokens"] - 1000 - sum(t["tokens"] for t in r["turns"] if t["kind"] == "call")) / max(1, n)
            out.append([(t["tokens"], t["tries"], grow) for t in r["turns"]])
    return out
def simulate(eps, seed, box, stop, inflight, frac, project, cap_turn, resamples, cap_q, speed=1.0, pool=POOL, search_s=1.0):
    rng = random.Random(seed); t = 0.0; box *= 60; stop_t = box - stop * 60
    active = []; done = launched = 0; peak = 0.0
    def new_q():
        ep = rng.choice(eps); turns = []; gen = 0
        for tok, tries, grow in ep:
            runaway = tok >= 8192
            if runaway:
                spend = cap_turn * (resamples + 1)
            else:
                spend = min(tok, cap_turn) * (tries if tries > 1 else 1)
            if gen + spend > cap_q:
                turns.append((cap_q - gen, grow)); break
            turns.append((int(spend * speed), grow)); gen += spend
        return {"turns": turns, "i": 0, "left": turns[0][0], "ctx": 1000.0, "state": "run", "until": 0.0}
    while t < box + 600 and (active or t < stop_t):
        live = sum(q["ctx"] for q in active)
        proj = sum(max(q["ctx"], project) for q in active)
        while t < stop_t and len(active) < inflight and (proj + project <= frac * pool or not active):
            q = new_q(); active.append(q); launched += 1; live += q["ctx"]; proj += max(q["ctx"], project)
        run = [q for q in active if q["state"] == "run"]
        if not run:
            t = min([q["until"] for q in active] + [t + 1.0]); 
            for q in active:
                if q["state"] == "tool" and q["until"] <= t: q["state"] = "run"
            continue
        rl = sum(q["ctx"] for q in run)
        dt = (24 + 9.11e-5 * rl) / 1000
        k = max(1, min(int(min(q["left"] for q in run)), 50))
        t += dt * k
        for q in run:
            q["left"] -= k; q["ctx"] += k
            if q["left"] <= 0:
                q["i"] += 1
                if q["i"] >= len(q["turns"]):
                    q["state"] = "end"; done += 1
                else:
                    q["left"] = max(1, q["turns"][q["i"]][0]); add = q["turns"][q["i"] - 1][1]; q["ctx"] += add
                    q["state"] = "tool"; q["until"] = t + search_s + add / 8000
                    if sum(x["ctx"] for x in active) > pool:  # evicted while waiting: its whole context is read again
                        q["until"] += q["ctx"] / 8000; t += q["ctx"] / 8000
        peak = max(peak, sum(q["ctx"] for q in active) / pool)
        active = [q for q in active if q["state"] != "end" and q["ctx"] < 131072]
        for q in active:
            if q["state"] == "tool" and q["until"] <= t: q["state"] = "run"
    return launched, done, peak
if __name__ == "__main__":
    eps = episodes()
    caps = dict(cap_turn=4096, resamples=1, cap_q=32768)
    grid = []
    for pool, label, search_s in ((641_000, "GPU embedder, 641K pool", 1.0), (1_050_000, "CPU embedder, ~1.05M pool", 2.5)):
        for inflight in (8, 10, 12, 14, 16, 20):
            for project in (40_000, 55_000, 70_000):
                for frac in (0.9, 1.0):
                    rs = [simulate(eps, sd, 100, 20, inflight, frac, project, pool=pool, search_s=search_s, **caps) for sd in range(24)]
                    L = sorted(r[0] for r in rs); P = sorted(r[2] for r in rs)
                    grid.append((label, inflight, project, frac, L[12], L[3], L[20], P[12], P[20]))
    for label in dict.fromkeys(g[0] for g in grid):
        best = sorted((g for g in grid if g[0] == label and g[8] <= 1.0), key=lambda g: -g[4])[:4]
        print(label)
        for g in best:
            print(f"  in flight {g[1]:>2}, plan {g[2]//1000}K each, fill to {g[3]:.2f}: launched median {g[4]} ({g[5]}-{g[6]}), pool peak {g[7]:.2f} / 90th {g[8]:.2f}")
