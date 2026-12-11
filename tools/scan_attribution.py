"""tools/scan_attribution.py: which BC+ answers the answer scan hits, by anonymous index only (canary rule)."""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qrkit import bcplus, contamination, convert, released  # noqa: E402

f = pd.read_parquet(ROOT / "runs/data/features.parquet")
reach = f[f.answer_seen_at.notna() & f.tokens.le(32768) & f.correct & f.tool_errors.le(5) & f.gold_chars.le(60)
          & ~f.attached_file & f.converted]
want = {(int(q), int(s)) for q, s in zip(reach.qid, reach.seed)}
answers, _urls = contamination.bcplus_targets(bcplus.load())
answers = sorted(answers)
sub_rows, word_rows = Counter(), Counter()
rows_sub, rows_word, seen_all = set(), set(), Counter()
n_conv = 0
for row in released.iter_rows((42, 43)):
    key = (int(row["qid"]), int(row["seed"]))
    try:
        msgs = convert.harmony_to_qwen(row)
    except convert.ConversionError:
        continue
    n_conv += 1
    text = " ".join(str(m.get("content") or "") + " " + str(m.get("reasoning_content") or "") for m in msgs)
    flat = " " + " ".join(contamination._words(text)) + " "
    for i, a in enumerate(answers):
        if a in flat:
            if f" {a} " in flat:
                seen_all[i] += 1
            if key in want:
                sub_rows[i] += 1
                rows_sub.add(key)
                if f" {a} " in flat:
                    word_rows[i] += 1
                    rows_word.add(key)
print(f"BC+ answers scanned (12+ chars): {len(answers)}; converted rows read: {n_conv}")
print(f"rows reaching the scan: {len(want)}; hit by substring: {len(rows_sub)}; hit with word edges: {len(rows_word)}")
print(f"distinct answers hitting (substring): {len(sub_rows)}; with word edges: {len(word_rows)}")
print("top answers by rows hit (anonymous index, rows hit at the scan, rows hit among ALL converted rows, words, chars):")
for i, c in word_rows.most_common(12):
    print(f"  answer#{i:<5d} {c:4d} {seen_all[i]:6d}  {len(answers[i].split())} words  {len(answers[i])} chars")
