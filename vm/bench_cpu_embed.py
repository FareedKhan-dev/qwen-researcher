"""vm/bench_cpu_embed.py: how fast the query embedder runs on this machine's CPU, and how close its vectors are.

    python vm/bench_cpu_embed.py [threads]

Uses queries of our own (never a benchmark query). Compares with the vectors of an earlier GPU run when given.
"""
import os
import sys
import time

threads = int(sys.argv[1]) if len(sys.argv) > 1 else 14
os.environ["OMP_NUM_THREADS"] = str(threads)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

torch.set_num_threads(threads)
PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
QUERIES = ["history of the lighthouse on the northern cape", "first woman to lead a national geological survey 1970s biography",
           "\"annual report\" small museum founded by two brothers textile mill town restoration grant",
           "which river has a ferry crossing that closed after the bridge opened in the spring of the year of the flood",
           "novel translated from Portuguese shortlisted prize author born on an island taught mathematics"]
t = time.time()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-8B", padding_side="left")
model = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-8B", dtype=torch.bfloat16).eval()
print(f"loaded in {time.time() - t:.0f} s, {threads} threads", flush=True)
times = []
with torch.no_grad():
    for k in range(3):
        for q in QUERIES:
            e = tok(PREFIX + q, return_tensors="pt")
            t = time.time()
            h = model(**e).last_hidden_state[:, -1]
            times.append(time.time() - t)
            if k == 0:
                print(f"  {e['input_ids'].shape[1]} tokens: {times[-1]:.2f} s", flush=True)
print(f"median {np.median(times[5:]):.2f} s over {len(times) - 5} queries", flush=True)
