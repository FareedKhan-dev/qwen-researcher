"""Simple checks on the finished notebook: banned characters and words in the prose, open placeholders, errors or
warnings in outputs, silent code cells, and names that must not appear (providers, places, local paths).

    .venv/Scripts/python.exe tools/plain_checks.py notebook/deep_research_on_one_gpu.ipynb
"""

import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BANNED = re.compile("[–—;]" + r"|\b(honest\w*|actually|\w+n't|it's|we're|that's|we've|I'm)\b", re.I)
OPEN = re.compile(r"\b(?:READING|INTRO|PART)_[A-Z_]+|\bTODO\b")
NAMES = re.compile(r"model" + "scope|hyper" + "stack|infra" + r"hub|magi" + r"cube|ali" + r"yun|\bP" + r"KT\b|kara" + r"chi|\+05:00|gm" + r"ail|C:[\\/]+Users", re.I)

nb = json.load(open(sys.argv[1], encoding="utf-8"))
bad, placeholders, errors, silent, names = [], [], [], [], []
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    outs = c.get("outputs", [])
    texts = ["".join(o.get("text") or (o.get("data") or {}).get("text/plain") or "") for o in outs]
    names += [(i, m.group(0)) for t in [src, *texts] for m in NAMES.finditer(t)]
    if c["cell_type"] == "markdown":
        bad += [(i, line[:90]) for line in re.sub(r"`[^`]*`|\$[^$]*\$", "", src).split("\n") if BANNED.search(line)]
        placeholders += [(i, m) for m in OPEN.findall(src)]
        continue
    errors += [(i, o.get("ename") or "stderr") for o in outs if o.get("output_type") == "error" or o.get("name") == "stderr"]
    silent += [] if outs else [i]
for what, found in (("dashes, semicolons, contractions or banned words", bad), ("open placeholders", placeholders), ("errors or warnings in outputs", errors),
                    ("code cells without output", silent), ("provider, place or path names", names)):
    print(f"  {what:<52}{found or 'none'}")
pics = sum(any("image/png" in (o.get("data") or {}) for o in c.get("outputs", [])) for c in nb["cells"])
print(f"  {len(nb['cells'])} cells, {sum(len(''.join(c['source']).split()) for c in nb['cells'] if c['cell_type'] == 'markdown'):,} words, "
      f"{sum(''.join(c['source']).count(chr(10)) + 1 for c in nb['cells'] if c['cell_type'] == 'code'):,} code lines, {pics} cells with a figure")
sys.exit(bool(bad or placeholders or errors or silent or names))
