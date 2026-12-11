"""tools/snippet_mismatch.py: where our highlighted snippets differ from their Lucene ones, by structure only.

Prints offsets, categories and a few characters of punctuation context around a sentence start: never a
query and never a snippet (the canary rule)."""
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrkit.browser import backend, validate as V  # noqa: E402
from qrkit.browser.render import Browser  # noqa: E402

n_cases = int(sys.argv[1]) if len(sys.argv) > 1 else 500
cases = V.load_cases()[:n_cases]
corpus = backend.Corpus([V.DOCS])
fixed = V.FixedSearcher()
br = Browser(backend.CorpusBackend(corpus, fixed))
kinds, ctx_before, examples = Counter(), Counter(), []


def squash(s):
    return re.sub(r"\s+", " ", s).strip()


for c in cases:
    theirs = V.page_items(c["logged"])
    fixed.docids = c["docids"]
    ours = V.page_items(br.call("browser.search", {"query": c["query"]}))
    view = re.search(r"viewing lines \[(\d+) - (\d+)\] of (\d+)", c["logged"])
    if view and int(view.group(2)) < int(view.group(3)):
        theirs = theirs[:-1]
    for k, it in enumerate(theirs):
        if k >= len(ours) or ours[k]["snippet"] == it["snippet"]:
            continue
        _t, body = backend.parse_page(c["docids"][k], corpus.text(c["docids"][k]) or "")
        if V._path(c["query"], body) != "highlighted":
            continue
        a, b = it["snippet"], ours[k]["snippet"]
        flat = squash(body)
        ta, tb = flat.find(squash(a)[:40]), flat.find(squash(b)[:40])
        if squash(a)[:40] == squash(b)[:40]:
            kinds["same start, differ later"] += 1
            i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            near = "…" in a[max(0, i - 4):i + 4] or "…" in b[max(0, i - 4):i + 4]
            kinds["   ...at a ' … ' junction" if near else "   ...inside a passage"] += 1
        elif ta < 0 or tb < 0:
            kinds["start not found in page (rendering?)"] += 1
        elif ta < tb:
            kinds["their passage starts earlier"] += 1
            ctx_before[repr(flat[max(0, ta - 3):ta])] += 1
        else:
            kinds["their passage starts later"] += 1
            ctx_before[repr(flat[max(0, ta - 3):ta])] += 1
for k, v in kinds.most_common():
    print(f"{v:5d}  {k}")
print("three characters before their passage start, when the starts differ:")
for k, v in ctx_before.most_common(15):
    print(f"   {v:4d}  {k}")
