"""vm/look.py: the counts of a running evaluation of the second harness, one line per question. No text is printed.

    python3 vm/look.py runs/eval/base_reading [LAST_N]
"""

import json
import sys
import time
from collections import Counter

run, last = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
rows = [json.loads(x) for x in open(f"{run}/results.jsonl", encoding="utf-8") if x.strip()]
launched = sum(1 for _ in open(f"{run}/launched.jsonl"))
for r in rows[-last:]:
    m = Counter(n["match"] for n in r["notes"])
    first = r["calls_log"][0].get("read") or [] if r["calls_log"] else []
    print(r["query_id"].rjust(5), r["end"][:13].ljust(13), "by", (r["by"] or "-").ljust(8), "calls", "/".join(str(r["calls"].get(k, 0)) for k in ("search", "open", "find")).ljust(7),
          "pages", str(r["pages_read"]).rjust(3), f"strong/some {m['strong']}/{m['some']}".ljust(18), f"first kept {sum(k != 'none' for _, k in first)}".ljust(14),
          "gold found/read/noted/opened", *[int(r[k]) for k in ("gold_found", "gold_read", "gold_noted", "gold_opened")],
          " tokens", str(r["generated_tokens"]).rjust(5), "context", str(r["prompt_tokens"]).rjust(5), "s", str(round(r["seconds"])).rjust(4),
          " cuts", r["cuts"], "plans", r["plans"], "misses", sum(t["kind"] == "miss" for t in r["turns"]), "notices", sum(bool(e.get("notice")) for e in r["calls_log"]))
print(len(rows), "of", launched, "ends", dict(Counter(r["end"].split(":")[0] for r in rows)), "by", dict(Counter(r["by"] for r in rows)),
      "gold read", sum(r["gold_read"] for r in rows), "noted", sum(r["gold_noted"] for r in rows), time.strftime("%H:%M:%S", time.gmtime()))
