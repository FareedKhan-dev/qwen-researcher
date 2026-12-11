"""scripts/prepare_data.py: from released trajectories to the student's training arrays (laptop, no paid call).

Steps: convert every row, build token sequences for rows passing the cheap filters, apply every filter in
order, draw the sealed selection, and save:
  runs/data/features.parquet   one row of features per trajectory (no text)
  runs/data/funnel.json        rows and questions after each filter
  runs/data/selection.json     teacher-demo questions, held-out and training order (qid, seed)
  runs/data/train.npz          token ids, loss masks and offsets, in the sealed order
  runs/data/held_out.npz       the same for the held-out set
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qrkit import answers, bcplus, config, contamination, convert, filters, released, template  # noqa: E402

OUT = config.RUNS / "data"


def features(row: dict, stats: dict, targets) -> tuple[dict, dict | None]:
    """One trajectory's feature row, and its built sequence when it reaches the token step."""
    st = stats[(int(row["qid"]), row["seed"])]
    # pandas reads a missing string back as NaN, not None, so anything that is not a string is missing
    exact = st["exact_answer"] if isinstance(st["exact_answer"], str) else None
    gold = st["gold"] if isinstance(st["gold"], str) else ""
    f = {"qid": int(row["qid"]), "seed": row["seed"], "converted": False, "error": "",
         "exact_answer": exact, "attached_file": bool(st["attached_file"]),
         "gold_chars": int(st["gold_chars"]), "correct": answers.rule_match(exact, gold),
         "tool_errors": int(st["tool_errors"]), "calls": int(st["calls"]), "tokens": None, "supervised": None,
         "answer_seen_at": None, "bc_answers": 0, "bc_urls": 0}
    try:
        msgs = convert.harmony_to_qwen(row)
        f["converted"] = True
    except convert.ConversionError as exc:
        f["error"] = str(exc)[:80]
        return f, None
    cheap = (f["exact_answer"] is not None and not f["attached_file"] and f["gold_chars"] <= config.SHORT_ANSWER_CHARS
             and f["correct"] and f["tool_errors"] <= 5)
    if not cheap:
        return f, None
    built = template.build_sequence(msgs)
    f["tokens"], f["supervised"] = built["tokens"], built["supervised"]
    if built["tokens"] > config.MAX_TRAIN_TOKENS:
        return f, None
    f["answer_seen_at"] = filters.answer_seen_at(msgs, gold)
    scan = contamination.answer_scan(built["text"], *targets)
    f["bc_answers"], f["bc_urls"] = scan["answers"], scan["urls"]
    return f, built


def save_arrays(path: Path, keys: list[tuple], seqs: dict) -> dict:
    ids = np.concatenate([np.asarray(seqs[k]["ids"], dtype=np.int32) for k in keys])
    mask = np.concatenate([np.asarray(seqs[k]["mask"], dtype=np.uint8) for k in keys])
    lengths = np.asarray([len(seqs[k]["ids"]) for k in keys], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez_compressed(path, ids=ids, mask=mask, offsets=offsets,
                        qid=np.asarray([k[0] for k in keys], dtype=np.int64),
                        seed=np.asarray([k[1] for k in keys], dtype=np.int64))
    return {"trajectories": len(keys), "tokens": int(lengths.sum()), "supervised": int(mask.sum()),
            "bytes": path.stat().st_size}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    st = pd.read_parquet(OUT / "released_stats.parquet")
    stats = {(int(r.qid), int(r.seed)): r._asdict() for r in st.itertuples(index=False)}
    targets = contamination.bcplus_targets(bcplus.load())
    rows, seqs = [], {}
    for i, row in enumerate(released.iter_rows((42, 43))):
        f, built = features(row, stats, targets)
        rows.append(f)
        if built is not None:
            seqs[(f["qid"], f["seed"])] = {"ids": built["ids"], "mask": built["mask"]}
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1:>6} rows, {len(seqs):>5} sequences built, {time.time() - started:6.1f} s", flush=True)
    feats = pd.DataFrame(rows)
    feats.to_parquet(OUT / "features.parquet", index=False)
    kept, funnel = filters.apply_filters(rows)
    (OUT / "funnel.json").write_text(json.dumps(funnel, indent=1), encoding="utf-8")
    print(f"  {'step':<72}{'rows':>7}{'questions':>11}")
    for s in funnel:
        print(f"  {s['step']:<72}{s['rows']:>7}{s['questions']:>11}")

    demo_pool = sorted(set(st[(st.gold_chars <= config.SHORT_ANSWER_CHARS) & ~st.attached_file].qid.astype(int)))
    sel = filters.select_in_order(kept, demo_pool)
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    tr = save_arrays(OUT / "train.npz", [tuple(k) for k in sel["train_order"]], seqs)
    ho = save_arrays(OUT / "held_out.npz", [tuple(k) for k in sel["held_out"]], seqs)
    print(f"  teacher-demo questions set aside: {len(sel['demo_questions'])}")
    print(f"  held out: {ho['trajectories']} trajectories, {ho['tokens']:,} tokens")
    print(f"  training order: {tr['trajectories']} trajectories, {tr['tokens']:,} tokens, "
          f"{tr['supervised'] / tr['tokens']:.1%} supervised, {tr['bytes'] / 2**20:.1f} MB on disk")
    print(f"  done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
