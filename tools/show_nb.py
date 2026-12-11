"""tools/show_nb.py: print a notebook's outputs as text, so every cell can be read without opening it.

    show_nb.py notebook/draft.ipynb [--section 03] [--code]
"""

import argparse
import re

import nbformat

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--section", default="")
ap.add_argument("--code", action="store_true")
a = ap.parse_args()
nb = nbformat.read(a.path, as_version=4)
for i, c in enumerate(nb.cells):
    sec = c.metadata.get("section", "")
    if a.section and not sec.startswith(a.section):
        continue
    if c.cell_type == "markdown":
        if a.code:
            print(f"--- [{i}] {sec} md\n{c.source}\n")
        continue
    head = next((x for x in c.source.splitlines() if x.startswith("# ----")), c.source.splitlines()[0])
    print(f"=== [{i}] {sec}: {head}")
    for o in c.outputs:
        if o.output_type == "stream":
            print(o.text.rstrip())
        elif o.output_type == "error":
            print("ERROR", o.ename, re.sub(r"\x1b\[[0-9;]*m", "", o.evalue)[:600])
        elif "text/plain" in o.get("data", {}) and "image/png" not in o["data"]:
            print(o["data"]["text/plain"][:1500])
    print()
