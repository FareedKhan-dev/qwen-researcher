#!/usr/bin/env bash
# vm/then.sh STEP PATTERN ROWS FILE: wait for a step that already runs (its command line matches PATTERN), mark it done in
# the chain's record if FILE holds ROWS lines, and go on with runs/chain/plan.json as it is on disk now. Used to change
# the later steps of a plan while an earlier one is running.
cd ~/qr
while pgrep -f "$2" > /dev/null; do sleep 3; done
n=$(wc -l < "$4")
[ "$n" = "$3" ] || { echo "$1 ended with $n of $3 rows"; exit 1; }
python3 - "$1" <<'EOF2'
import json, sys, time
p = "runs/chain/state.json"
s = json.load(open(p))
s["steps"].setdefault(sys.argv[1], {}).update(ok=True, end=time.time())
json.dump(s, open(p, "w"), indent=1)
EOF2
exec python3 -u vm/chain.py runs/chain/plan.json
