#!/usr/bin/env bash
set -eu
run=$1
out=$2
lane=$3
count=$4
cd "$run"
mapfile -t keys < <(python3 - "$out" "$lane" "$count" <<'PY'
from pathlib import Path
import json,sys
out=Path(sys.argv[1]);rows=[]
for f in sorted((out/'plans').glob('*/check.json')):
 r=json.loads(f.read_text());rows.append((max(v['hold_p95_mm']+.32*v['hold_max_mm'] for v in r['landmarks'].values()),r['key']))
print(*[k for _,k in sorted(rows)][int(sys.argv[2])::int(sys.argv[3])],sep='\n')
PY
)
for key in "${keys[@]}"; do
 if test -s "$out/final/$key/check.json"; then continue; fi
 bash a1-hoi-refinement/runtime.sh "$out/code/refine.py" "$run" "$out" "$key" || echo "FAILED $key"
done
