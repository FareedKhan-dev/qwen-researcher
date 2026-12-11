"""vm/eval_general.py: the test loop of vm/eval_run.py with Qwen's other suggested sampling (amendment 6).

The sealed test uses the setting Qwen suggests for precise tasks: temperature 0.6 and no presence penalty. For
general tasks it suggests temperature 1.0 and a presence penalty of 1.5. This script changes those two numbers
and nothing else, then hands over to eval_run.main with the arguments it was given.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qrkit import config  # noqa: E402

GENERAL = {"temperature": 1.0, "presence_penalty": 1.5}


def main() -> None:
    import eval_run

    assert set(GENERAL) <= set(config.SAMPLING), "eval_run reads its sampling from config.SAMPLING"
    config.SAMPLING.update(GENERAL)
    print(f"  sampling: {config.SAMPLING}", flush=True)
    eval_run.main()


if __name__ == "__main__":
    main()
