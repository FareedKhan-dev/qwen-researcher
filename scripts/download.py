"""scripts/download.py: fetch every approved source into its own folder under data/raw.

Each source goes to a new folder data/raw/<name>/. Nothing outside the project is
written: HF_HOME points inside the project before huggingface_hub is imported.
A manifest with the revision, size and sha256 of every file goes to
notes/downloads.json. Rerunning skips files already present with the right size.

Usage:
    .venv/Scripts/python.exe scripts/download.py            # every source
    .venv/Scripts/python.exe scripts/download.py or_dataset # one source
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-home"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "notes" / "downloads.json"

# name: (repo_id, repo_type, allow_patterns, why)
SOURCES = {
    "or_dataset": (
        "OpenResearcher/OpenResearcher-Dataset", "dataset",
        ["seed_42/*", "seed_43/*", "README.md"],
        "the released GPT-OSS-120B trajectories, seeds 42 and 43 (MIT card, CC-BY-NC questions)",
    ),
    "bcplus_queries": (
        "Tevatron/browsecomp-plus", "dataset",
        ["data/*", "README.md"],
        "BrowseComp-Plus queries with gold and evidence doc ids (MIT, canary-encrypted)",
    ),
    "bcplus_corpus": (
        "Tevatron/browsecomp-plus-corpus", "dataset",
        ["data/*", "README.md"],
        "the 100,195-document BC+ corpus, for snippet validation and the URL map (MIT)",
    ),
    "or_evallogs": (
        "OpenResearcher/OpenResearcher-Eval-Logs", "dataset",
        ["browsecomp_plus/*", "README.md"],
        "OpenResearcher-30B-A3B's BC+ runs and GPT-4.1 verdicts (plaintext BC+ inside)",
    ),
    "or_corpus": (
        "OpenResearcher/OpenResearcher-Corpus", "dataset",
        ["data/train-00000-of-00098.parquet", "data/train-00001-of-00098.parquet", "README.md"],
        "corpus shards 0 and 1 (gold pages first, then FineWeb) for the teacher demo",
    ),
    "qwen35_4b_tok": (
        "Qwen/Qwen3.5-4B", "model",
        ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
         "merges.txt", "chat_template.jinja", "LICENSE", "README.md"],
        "the student's tokenizer, chat template and config (Apache-2.0); no weights on the laptop",
    ),
    "qwen35_08b": (
        "Qwen/Qwen3.5-0.8B", "model",
        ["*"],
        "a small Qwen3.5 for the CPU rehearsal of the exact token loop (Apache-2.0)",
    ),
}


def sha256(path: Path) -> str:
    """Hash a file in 8 MB blocks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> dict:
    """Download one source and return its manifest entry."""
    repo_id, repo_type, patterns, why = SOURCES[name]
    api = HfApi()
    info = (api.dataset_info if repo_type == "dataset" else api.model_info)(repo_id)
    target = RAW / name
    target.mkdir(parents=True, exist_ok=True)

    started = time.time()
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=info.sha,
        allow_patterns=patterns,
        local_dir=str(target),
        max_workers=4,
    )
    files = []
    for p in sorted(target.rglob("*")):
        if p.is_file() and ".cache" not in p.parts:
            files.append({
                "path": p.relative_to(ROOT).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            })
    return {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "revision": info.sha,
        "why": why,
        "downloaded_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "seconds": round(time.time() - started, 1),
        "files": files,
    }


def main(names: list[str]) -> None:
    manifest = {}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name in names:
        entry = fetch(name)
        manifest[name] = entry
        MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        total = sum(f["bytes"] for f in entry["files"])
        print(f"  {name:<15} {len(entry['files']):>3} files  {total / 2**30:6.2f} GiB  "
              f"rev {entry['revision'][:10]}  {entry['seconds']:7.1f} s", flush=True)
    grand = sum(f["bytes"] for e in manifest.values() for f in e["files"])
    print(f"  {'all sources':<15} {grand / 2**30:6.2f} GiB on disk, manifest {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(SOURCES)
    unknown = [n for n in chosen if n not in SOURCES]
    if unknown:
        sys.exit(f"unknown source(s): {unknown}; choose from {list(SOURCES)}")
    main(chosen)
