"""scripts/rehearse_reading.py: the second harness on the laptop with a real, very small model (Qwen3.5-0.8B, CPU).

    .venv/Scripts/python.exe scripts/rehearse_reading.py [--calls 4] [--question 0]

No score comes out of this. It walks the exact token path with text a Qwen model really writes: the searcher's calls, a
thought that is cut and turned into a search, notes written without thinking, and the writer. The question is one of the
20 set aside from the training pool, the library is the small one with keyword search, never the benchmark.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from teacher_demo import INDEX, questions  # noqa: E402

from qrkit import config, reading, template  # noqa: E402
from qrkit.browser import passages  # noqa: E402
from qrkit.browser.backend import Bm25Searcher, Corpus  # noqa: E402

LAST = "\n</think>\n\nExplanation:"


class Local:
    """The three roles on transformers. No cache between turns, so a rehearsal keeps its contexts short."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(str(config.RAW / "qwen35_08b"), dtype=torch.float32).eval()
        self.spent = []

    def complete(self, ids, max_new, stops, sample):
        torch, t0 = self.torch, time.time()
        kw = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20} if sample else {"do_sample": False}
        with torch.no_grad():
            out = self.model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long), max_new_tokens=max_new,
                                      eos_token_id=list(stops), pad_token_id=template.ENDOFTEXT, **kw)[0][len(ids):].tolist()
        self.spent.append((len(ids), len(out), time.time() - t0))
        stopped = bool(out) and out[-1] in stops
        return out, out[-1] if stopped else None, "stop" if stopped else "length"

    def turn(self, ids, max_new, seed):
        out, stop_id, finish = self.complete(ids, max_new, template.STOP_IDS, True)
        print(f"    searcher: {len(ids)} tokens in, {len(out)} out, {finish}, {self.spent[-1][2]:.0f} s", flush=True)
        return out, stop_id, finish

    def replies(self, talks, *, thinking, max_tokens, role, seed):
        tok, stops, texts = template.tokenizer(), (template.IM_END, template.ENDOFTEXT), []
        for talk in talks:
            ids = template.encode(tok.apply_chat_template(talk, tokenize=False, add_generation_prompt=True, enable_thinking=thinking))
            out, _, finish = self.complete(ids, min(max_tokens, 200) if thinking else max_tokens, stops, thinking)
            text = tok.decode(out, skip_special_tokens=True)
            if thinking and template.THINK_END in out:
                text = tok.decode(out[out.index(template.THINK_END) + 1:], skip_special_tokens=True)
            elif thinking:
                more, _, _ = self.complete(ids + out + template.encode(LAST), 120, stops, True)
                text = "Explanation:" + tok.decode(more, skip_special_tokens=True)
            print(f"    {role}: {len(ids)} tokens in, {len(out)} out, {finish}, {self.spent[-1][2]:.0f} s", flush=True)
            texts.append(text)
        return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=4)
    ap.add_argument("--question", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    q = questions()[a.question]
    corpus = Corpus(sorted((config.RAW / "or_corpus" / "data").glob("*.parquet")))
    searcher, ranker, model = Bm25Searcher(corpus, INDEX), passages.Ranker.load(), Local()
    s = dataclasses.replace(reading.Settings(), per_search=2, page_tokens=400, note_tokens=90, previews=2, max_calls=a.calls, max_turn=220, keep=80, write_always=True)
    print(f"  ready in {time.time() - t0:.0f} s\n  question: {q['question'][:300]}", flush=True)
    res = reading.run_question(q["question"], model, corpus, searcher, ranker, s)
    for n in res["notes"]:
        print(f"  note [{n['match']}] {n['title'][:60]!r}: {n['facts'][:140]!r} answer {n['answer'][:60]!r}")
    for e, t in zip(res["calls_log"], [t for t in res["turns"] if t["kind"] == "call"]):
        print(f"  call {e['name']} {str(e['args'])[:120]} forced={t['forced']} read={e.get('read')} notice={e.get('notice')}")
    print(f"  end {res['end']}, answered by the {res['by']}: {res['answer'][:400]!r}\n  writer: {res['writer_answer'][:300]!r}\n  {time.time() - t0:.0f} s")
    print("\n  ---- the searcher's context, the last 2,500 characters ----\n" + template.tokenizer().decode(res["ids"])[-2500:])


if __name__ == "__main__":
    main()
