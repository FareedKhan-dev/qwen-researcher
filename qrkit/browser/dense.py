"""qrkit/browser/dense.py: dense search over the BrowseComp-Plus corpus, as their service did it.

The document side is the official Tevatron index (Tevatron/browsecomp-plus-indexes, four pickled
`(reps, lookup)` shards of Qwen3-Embedding-8B vectors, float32). The query side follows their searcher
(read, not copied): the embedder's own tokenizer on the instruction prefix plus the query, left padding,
at most 8,192 tokens, float16 autocast, the last token's hidden state, L2-normalized, then a flat inner
product over every document. We keep the document matrix in CPU memory and score with one matrix-vector
product, which is the same arithmetic as their flat FAISS index without the dependency. Runs on the VM.
"""

from __future__ import annotations

import glob
import os
import pickle
import threading

import numpy as np

PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
MODEL = "Qwen/Qwen3-Embedding-8B"
MAX_QUERY_TOKENS = 8192


def load_index(pattern: str) -> tuple[np.ndarray, list[str]]:
    """Every shard's vectors stacked in file order, and the docid of each row."""
    files = sorted(glob.glob(os.path.expanduser(pattern)))  # callers pass '~/qr/...' through a shell quote
    if not files:
        raise FileNotFoundError(f"no index shards match {pattern}")
    reps, lookup = [], []
    for f in files:
        with open(f, "rb") as fh:
            r, ids = pickle.load(fh)
        reps.append(np.asarray(r, dtype=np.float32))
        lookup.extend(str(x) for x in ids)
    matrix = np.concatenate(reps)
    if matrix.shape[0] != len(lookup):
        raise RuntimeError(f"index rows {matrix.shape[0]} and lookup {len(lookup)} differ")
    return matrix, lookup


class DenseSearcher:
    """`search(query, topn) -> [(docid, score)]`, the interface the corpus backend calls."""

    def __init__(self, index_pattern: str, model: str = MODEL, device: str = "cuda", dtype: str = "float16"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.matrix, self.lookup = load_index(index_pattern)
        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        self.model = AutoModel.from_pretrained(model, torch_dtype=self.dtype).to(device).eval()
        self.device = device
        self.lock = threading.Lock()  # one query at a time on the GPU; each takes tens of milliseconds

    def encode(self, query: str) -> np.ndarray:
        torch = self.torch
        enc = self.tokenizer(PREFIX + query, padding=True, truncation=True, max_length=MAX_QUERY_TOKENS,
                             return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.lock, torch.no_grad(), torch.autocast(device_type=self.device.split(":")[0], dtype=self.dtype):
            hidden = self.model(**enc, return_dict=True).last_hidden_state
            rep = torch.nn.functional.normalize(hidden[:, -1], p=2, dim=-1)  # left padding: the last token
        return rep.float().cpu().numpy()[0]

    def search(self, query: str, topn: int) -> list[tuple[str, float]]:
        scores = self.matrix @ self.encode(query)
        top = np.argpartition(-scores, min(topn, len(scores) - 1))[:topn]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.lookup[i], float(scores[i])) for i in top]
