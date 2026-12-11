"""scripts/validate_snippets.py: our search pages against OpenResearcher-30B's logged BC+ pages (laptop, free).

Rebuilds every cached logged page (scripts/snippet_cases.py) through the real browser renderer, once per
snippet configuration, and counts the results whose snippet line is identical. Prints match rates only;
the logged queries come from BC+ questions and are never printed.

    .venv/Scripts/python.exe -X utf8 scripts/validate_snippets.py [config ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qrkit import config  # noqa: E402
from qrkit.browser import validate  # noqa: E402

CONFIGS = {
    "v1": ("v1", {}),
    "guess": ("lucene", {"rules": "guess"}),
    "guess+newline": ("lucene", {"rules": "guess", "newline_breaks": True}),
    "guess+digits": ("lucene", {"rules": "guess", "digit_starts": True}),
    "guess+any_period": ("lucene", {"rules": "guess", "any_after_period": True}),
    "jdk": ("lucene", {"rules": "jdk", "first_passage_quirk": False}),
    "jdk+quirk": ("lucene", {"rules": "jdk", "first_passage_quirk": True}),
    "jdk+quirk+docfreq": ("lucene", {"rules": "jdk", "first_passage_quirk": True, "weight_by_doc_freq": True}),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CONFIGS)
    cases = validate.load_cases()
    out = config.RUNS / "data" / "snippet_validation.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    results = results if isinstance(results, dict) and "configs" in results else {"configs": {}}
    for name in names:
        t0 = time.time()
        impl, rules = CONFIGS[name]
        r = validate.score_cases(cases, rules, impl)
        r["pages"] = len(cases)
        r["seconds"] = round(time.time() - t0)
        results["configs"][name] = r
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")
        paths = "  ".join(f"{k} {v['equal']}/{v['items']} ({v['rate']:.1%})" for k, v in r["by_path"].items())
        print(f"{name:16s} equal {r['equal']:6d} of {r['items']:6d} = {r['rate']:.1%}  fallbacks {r['fallbacks']}"
              f"  [{paths}]  {r['seconds']} s", flush=True)
