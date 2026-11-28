#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
here="$PWD/a1-recorded-camera"
# The task lists are disjoint. Re-running a lane reuses completed, hash-verified clips.
i=$1
mapfile -t keys < <(python3 - "$here" "$i" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
jobs=sorted((json.loads(t.read_text()) for t in (p/'tasks').glob('*/input.json')),key=lambda m:(-m['frames'],m['key']))
loads=[0]*3;groups=[[] for _ in loads]
for m in jobs:
    n=loads.index(min(loads));groups[n].append(m['key']);loads[n]+=m['frames']
print(*groups[int(sys.argv[2])],sep='\n')
PY
)
if [[ "${2:-}" == tail ]]; then keys=("${keys[@]:15}"); fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for ((j=0; j<${#keys[@]}; j+=5)); do
    bash run_env41.sh "$here/render.py" "${keys[@]:j:5}" || true
done
