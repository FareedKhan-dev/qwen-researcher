"""tools/bc_scan.py: no plaintext of the benchmark in anything we might show (the canary rule).

    .venv/Scripts/python.exe tools/bc_scan.py notebook/draft.ipynb notes/ notebook/sections/ qrkit/ scripts/ ...

Looks in every given file for (a) any eight words in a row from a BrowseComp-Plus question, (b) any gold answer of
at least two words and ten letters, (c) any search query of at least five words that a model sent on a benchmark
question, ours or the published 30B model's. Prints files, kinds and question ids, never the text. Exits 1 on a hit.
Images are not read: a figure's text comes from a cell, and cells are scanned. Training questions are not secret.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import bcplus, config  # noqa: E402

SKIP = {".png", ".sqlite", ".npz", ".npy", ".parquet", ".pyc", ".safetensors", ".gz", ".bin"}
WORDS = re.compile(r"[^\W_]+")


def words(text: str) -> list[str]:
    return WORDS.findall(text.lower())


def queries() -> dict[str, str]:
    """Every search query a model sent on a benchmark question -> the question's id."""
    out = {}
    for p in (config.RUNS / "vm").rglob("results.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                for t in r.get("turns", []):
                    q = (t.get("args") or {}).get("query")
                    if isinstance(q, str):
                        out[" ".join(words(q))] = str(r["query_id"])
    for p in sorted((config.RAW / "or_evallogs" / "browsecomp_plus" / "OpenResearcher_30B_A3B").glob("node_0_shard_*.jsonl")):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                for m in d["messages"]:
                    for c in m.get("tool_calls") or []:
                        a = (c.get("function") or {}).get("arguments")
                        a = json.loads(a) if isinstance(a, str) and a.startswith("{") else a
                        if isinstance(a, dict) and isinstance(a.get("query"), str):
                            out[" ".join(words(a["query"]))] = str(d["qid"])
    return {q: i for q, i in out.items() if len(q.split()) >= 5}


def main(paths: list[str]) -> None:
    grams, golds = {}, {}
    for r in bcplus.load():
        w = words(r["query"] if "query" in r else r["question"])
        for i in range(len(w) - 7):
            grams[" ".join(w[i:i + 8])] = r["query_id"]
        a = " ".join(words(r["answer"]))
        if len(a.split()) >= 2 and len(a) >= 10:
            golds[a] = r["query_id"]
    asked = queries()
    by_len: dict[int, dict[str, tuple[str, str]]] = {}
    for kind, table in (("answer", golds), ("query", asked)):
        for text, qid in table.items():
            by_len.setdefault(len(text.split()), {})[text] = (kind, qid)
    files = []
    for p in map(Path, paths):
        files += [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts] if p.is_dir() else [p]
    hits = 0
    for f in files:
        if f.suffix in SKIP:
            continue
        w = words(f.read_text(encoding="utf-8", errors="ignore"))
        found = set()
        for i in range(len(w) - 7):
            g = " ".join(w[i:i + 8])
            if g in grams:
                found.add(("question", grams[g]))
        for n, table in by_len.items():
            for i in range(len(w) - n + 1):
                g = " ".join(w[i:i + n])
                if g in table:
                    found.add(table[g])
        for kind, qid in sorted(found):
            hits += 1
            print(f"  {f.name}: {kind} of question {qid}")
    print(f"  scanned {len(files)} files for {len(grams):,} question pieces, {len(golds)} answers and {len(asked):,} queries: {hits} hits")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
