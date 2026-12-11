"""scripts/profile_released.py: measure every released trajectory of seeds 42 and 43 (no paid call).

Writes runs/data/released_stats.parquet (one row per trajectory) and prints a census.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from qrkit import config, released  # noqa: E402

OUT = config.RUNS / "data" / "released_stats.parquet"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    started, rows = time.time(), []
    for i, row in enumerate(released.iter_rows((42, 43))):
        rows.append(released.trajectory_stats(row))
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1:>6} rows measured, {time.time() - started:6.1f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    n = len(df)
    print(f"  {n} trajectories from {df.qid.nunique()} questions written to {OUT.relative_to(ROOT)}")
    print("  status       ", df.status.value_counts().to_dict())
    print("  malformed rows", int((df.malformed > 0).sum()), f"({(df.malformed > 0).mean():.1%})")
    print("  final present ", int((df.finals == 1).sum()), "| exact answer found", int(df.exact_answer.notna().sum()))
    print("  attached file ", int(df.attached_file.sum()), "| boxed gold", int(df.boxed.sum()))
    q = df[["calls", "search", "open", "find", "tool_errors", "not_found", "chars_total"]].quantile([.5, .9, 1.0])
    print(q.round(0).astype(int).to_string())


if __name__ == "__main__":
    main()
