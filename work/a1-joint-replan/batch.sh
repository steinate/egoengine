#!/bin/bash
set -eu
run=$1
out=$2
lane=$3
lanes=$4
mkdir -p "$out"
cd "$run"
mapfile -t keys < <(python3 - "$run" "$lane" "$lanes" <<'PY'
from pathlib import Path
import json,sys
rows=[json.loads(f.read_text()) for f in (Path(sys.argv[1])/'a1-recorded-camera/tasks').glob('*/input.json')]
print(*[m['key'] for m in sorted(rows,key=lambda m:-m['frames'])][int(sys.argv[2])::int(sys.argv[3])],sep='\n')
PY
)
for key in "${keys[@]}"; do
 if test -s "$out/plans/$key/check.json"; then continue; fi
 bash a1-hoi-refinement/runtime.sh "$run/a1-joint-replan/code/replan.py" "$run" "$out" "$key" || echo "FAILED $key"
done
