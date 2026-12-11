"""scripts/fetch_test_data.py: what the tests read, at the revisions the study used.

    python scripts/fetch_test_data.py

Reads notes/downloads.json and downloads only these files, checking each one's sha256 against the study's copy:
- the student's tokenizer and config (Qwen/Qwen3.5-4B, about 11 MB, no weights) into data/raw/qwen35_4b_tok,
- the first file of the released trajectories' seed 42 (OpenResearcher-Dataset, 145 MB) into data/raw/or_dataset, for the
  test that replays three of the teacher's trajectories through the agent loop.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
WANTED = {"qwen35_4b_tok": None, "or_dataset": {"seed_42/train-00000-of-00003.parquet"}}  # None: every file the study kept


def main() -> None:
    manifest = json.loads((ROOT / "notes" / "downloads.json").read_text(encoding="utf-8"))
    for name, only in WANTED.items():
        entry = manifest[name]
        dest = ROOT / "data" / "raw" / name
        for f in entry["files"]:
            inner = f["path"].split(f"{name}/", 1)[1]
            if only is not None and inner not in only:
                continue
            got = Path(hf_hub_download(entry["repo_id"], inner, revision=entry["revision"], repo_type=entry["repo_type"],
                                       local_dir=dest))
            if hashlib.sha256(got.read_bytes()).hexdigest() != f["sha256"]:
                sys.exit(f"{name}/{inner}: its sha256 differs from the study's copy")
            print(f"  {name}/{inner:<44}{f['bytes']:>14,} bytes  sha256 as in the study")


if __name__ == "__main__":
    main()
