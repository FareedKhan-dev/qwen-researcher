#!/bin/sh
# Every check the finished notebook has to pass, in one go.   sh tools/final_checks.sh
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
NB=notebook/deep_research_on_one_gpu.ipynb
echo "== tests"; $PY -m pytest -p no:warnings 2>&1 | grep -E "passed|failed"
echo "== lint"; $PY -m pyflakes qrkit scripts vm tests tools notebook/build.py && echo "  clean"
echo "== layout"; $PY tools/wrap_code.py
echo "== prose"; $PY tools/notebook_prose.py; $PY tools/humanizer_scan.py notebook/build/prose.md | tail -1
$PY tools/plain_checks.py $NB
echo "== scans"; $PY tools/bc_scan.py $NB notebook/sections notes qrkit scripts tests vm tools CLAUDE.md | tail -1
$PY tools/key_scan.py notebook qrkit scripts tests vm tools notes CLAUDE.md | tail -1
$PY tools/trace_numbers.py $NB | tail -1
