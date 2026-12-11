"""qrkit/bcplus.py: BrowseComp-Plus, kept encrypted everywhere a reader could see it.

Every field of the released queries except `query_id` is obfuscated: base64 text XORed with the SHA-256 of
the dataset's canary string, repeated. The canary is read at run time from the downloaded dataset card, so
it never appears in our code or outputs. Decrypted rows go only to git-ignored `runs/bcplus/`. Functions
here return ids, counts and docids; nothing prints a question or an answer. The output scanner checks
notebook outputs and figure text for any decrypted question or answer.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import re
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

from . import config

QUERIES = config.RAW / "bcplus_queries"
CORPUS = config.RAW / "bcplus_corpus"
DECRYPTED = config.RUNS / "bcplus" / "decrypted.jsonl"  # git-ignored; never printed


def _canary() -> str:
    """The canary string, read from the dataset card's own decryption snippet."""
    card = (QUERIES / "README.md").read_text(encoding="utf-8")
    hit = re.search(r'^CANARY = "([^"]+)"', card, flags=re.MULTILINE)
    if not hit:
        raise RuntimeError("the dataset card no longer holds the canary line")
    return hit.group(1)


def _decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    digest = hashlib.sha256(password.encode("utf-8")).digest()
    key = (digest * (len(encrypted) // len(digest) + 1))[: len(encrypted)]
    return bytes(a ^ b for a, b in zip(encrypted, key)).decode("utf-8")


def _docs(entries, password: str, with_url: bool) -> list:
    out = []
    for d in entries or []:
        docid = _decrypt(d["docid"], password)
        out.append({"docid": docid, "url": _decrypt(d["url"], password)} if with_url else docid)
    return out


def decrypt_all(force: bool = False) -> Path:
    """Write the decrypted queries to runs/bcplus/decrypted.jsonl (ids, text, answers, docids, urls).

    Negative documents keep only their docids. Returns the path; prints nothing.
    """
    if DECRYPTED.exists() and not force:
        return DECRYPTED
    password = _canary()
    DECRYPTED.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((QUERIES / "data").glob("*.parquet")):
        for r in pq.read_table(path).to_pylist():
            rows.append({
                "query_id": r["query_id"],
                "question": _decrypt(r["query"], password),
                "answer": _decrypt(r["answer"], password),
                "gold": _docs(r["gold_docs"], password, with_url=True),
                "evidence": _docs(r["evidence_docs"], password, with_url=True),
                "negatives": _docs(r["negative_docs"], password, with_url=False),
            })
    rows.sort(key=lambda r: int(r["query_id"]))
    with DECRYPTED.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return DECRYPTED


@lru_cache(maxsize=1)
def load() -> tuple[dict, ...]:
    """The decrypted rows, for internal use only. Never print a field other than ids and counts."""
    path = decrypt_all()
    return tuple(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)


def query_ids() -> list[str]:
    return [r["query_id"] for r in load()]


def permutation(seed: int = config.QUESTION_SEED) -> list[str]:
    """The sealed evaluation order: every query id, shuffled once with the sealed seed."""
    ids = sorted(query_ids(), key=int)
    random.Random(seed).shuffle(ids)
    return ids


def doc_ids(query_id: str) -> dict:
    """Gold and evidence docids of one question (ids only)."""
    row = next(r for r in load() if r["query_id"] == query_id)
    return {"gold": [d["docid"] for d in row["gold"]], "evidence": [d["docid"] for d in row["evidence"]]}


def shape() -> dict:
    """Counts a reader may see: questions, and gold, evidence and negative pages per question."""
    rows = load()
    per = lambda key: [len(r[key]) for r in rows]
    return {"questions": len(rows), "gold": per("gold"), "evidence": per("evidence"), "negatives": per("negatives")}


def _shingles(text: str, n: int = 8) -> set[str]:
    words = re.findall(r"\w+", (text or "").lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


@lru_cache(maxsize=1)
def _leak_index() -> tuple[frozenset, frozenset]:
    rows = load()
    shingles = frozenset(s for r in rows for s in _shingles(r["question"]))
    answers = frozenset(a for a in (" ".join(re.findall(r"\w+", r["answer"].lower())) for r in rows)
                        if len(a) >= 12)  # short answers (years, single names) would match ordinary text
    return shingles, answers


def leaks(text: str) -> dict:
    """How much of `text` repeats BrowseComp-Plus questions (8-word shingles) or long answers."""
    shingles, answers = _leak_index()
    found = _shingles(text) & shingles
    flat = " ".join(re.findall(r"\w+", (text or "").lower()))
    return {"question_shingles": len(found), "answers": sum(1 for a in answers if a in flat)}


# ---- the splits (sealed with the hypotheses) -------------------------------------------------------------
DEV_SIZE = 60
SMOKE_SIZE = 3


def splits(seed: int = config.QUESTION_SEED) -> dict[str, list[str]]:
    """Question ids by role, all from one seeded permutation of the 830 queries.

    test:  the permutation from its start; the sealed time box decides how many are launched.
    dev:   its last 60, for trial and error on the training recipe; never part of a test.
    smoke: the 3 before dev, only to check the harness; never scored.
    """
    perm = permutation(seed)
    k = DEV_SIZE + SMOKE_SIZE
    return {"test": perm[:-k], "dev": perm[-DEV_SIZE:], "smoke": perm[-k:-DEV_SIZE]}


def eval_items_file() -> Path:
    """runs/bcplus/eval_items.jsonl: what the VM's eval loop needs per question (plaintext, git-ignored)."""
    out = config.RUNS / "bcplus" / "eval_items.jsonl"
    rows = {r["query_id"]: r for r in load()}
    sp = splits()
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for split in ("smoke", "dev", "test"):
            for qid in sp[split]:
                r = rows[qid]
                f.write(json.dumps({"query_id": qid, "split": split, "question": r["question"], "answer": r["answer"],
                                    "gold": [d["docid"] for d in r["gold"]],
                                    "evidence": [d["docid"] for d in r["evidence"]]}, ensure_ascii=False) + "\n")
    return out
