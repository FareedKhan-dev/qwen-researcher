"""Collect every markdown cell of the notebook's sections into one file, for the style scans.

    .venv/Scripts/python.exe tools/notebook_prose.py   -> notebook/build/prose.md
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebook"))
sys.path.insert(0, str(ROOT))
import build  # noqa: E402

out = ROOT / "notebook" / "build" / "prose.md"
out.parent.mkdir(parents=True, exist_ok=True)
parts = []
for f in sorted((ROOT / "notebook" / "sections").glob("*.txt")):
    for cell in build.parse(f):
        if cell.cell_type == "markdown":
            parts.append(cell.source)
out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
words = sum(len(p.split()) for p in parts)
print(f"  {len(parts)} markdown cells, {words:,} words -> {out.relative_to(ROOT).as_posix()}")
