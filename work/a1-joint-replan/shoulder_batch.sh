#!/usr/bin/env bash
set -eu
cd "$1"
d="$PWD/a1-joint-replan"
mapfile -t ks < <(python3 - "$d" "$2" <<'PY'
import sys,json
from pathlib import Path
d=Path(sys.argv[1]);x=json.loads((d/'humeral.json').read_text())
print(*[k for k,row in x.items() if max(y['peak_deg'] for y in row['after'].values())>90][int(sys.argv[2])::3],sep='\n')
PY
)
for k in "${ks[@]}"; do
  bash a1-hoi-refinement/runtime.sh "$d/code/precision.py" "$PWD" --shoulder "$k" || echo "FAILED $k"
done
