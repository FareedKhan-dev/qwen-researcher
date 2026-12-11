"""Load control for the KV pool: older questions first, the youngest wait, nothing deadlocks."""

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vm"))
import eval_run  # noqa: E402


def test_older_questions_keep_their_place():
    r = eval_run.Residency(capacity=100, headroom=0)
    for q, n in (("a", 40), ("b", 50), ("c", 30), ("d", 10)):
        r.enter(q, n)
    assert r.residents() == {"a", "b", "d"}, "c does not fit beside a and b, and d fills the gap"
    r.need["a"] = 95
    assert r.residents() == {"a"}, "a grew: every younger question waits"
    r.leave("a")
    assert r.residents() == {"b", "c", "d"}


def test_the_oldest_always_runs():
    r = eval_run.Residency(capacity=10, headroom=0)
    r.enter("a", 500)
    r.enter("b", 500)
    assert r.residents() == {"a"}
    assert r.wait_turn("a", 900) < 1.0


def test_growing_contexts_never_exceed_the_pool_and_all_finish():
    r = eval_run.Residency(capacity=300, headroom=0)
    lock, running, peak, done = threading.Lock(), {}, {"v": 0}, []

    def episode(q: str, turns: int, step: int) -> None:
        ctx = 10
        for _ in range(turns):
            ctx += step
            r.wait_turn(q, ctx)
            with lock:
                running[q] = ctx
                peak["v"] = max(peak["v"], sum(running.values()))
            time.sleep(0.004)
            with lock:
                running.pop(q)
        r.leave(q)
        with lock:
            done.append(q)

    names = [f"q{i}" for i in range(8)]
    for q in names:
        r.enter(q, 10)
    threads = [threading.Thread(target=episode, args=(q, 12, 10 + 2 * i)) for i, q in enumerate(names)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert sorted(done) == sorted(names), "every question finishes"
    assert r.waits > 0, "the load was heavy enough to make some wait"
    assert peak["v"] <= 300 * 1.35, "turns already running may overlap a little, never by a whole pool"


def test_wall_clock_leaves_out_waiting():
    from qrkit import agent, template
    ids = template.tokenizer().encode("thinking</think>\n\nExact Answer: 7<|im_end|>", add_special_tokens=False)
    waited = {"s": 0.0}

    def generate(prompt, max_new):
        waited["s"] += 5000.0  # as if the question had waited more than its whole safety net
        return ids, template.IM_END, "stop"

    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    res = agent.run_episode(msgs, generate, browser=None, clock=lambda: time.time() - waited["s"])
    assert res["end"] == "answered"
