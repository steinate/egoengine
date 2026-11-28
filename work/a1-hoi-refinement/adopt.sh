#!/usr/bin/env bash
# Validate and render before changing the single selected episode for a task.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d"
k=$1
v=$2
folder="$k-$v"
if [[ "$k" != close_the_laptop ]]; then bash runtime.sh validate.py "$k" "$folder" previous; fi
bash runtime.sh windows.py "$k" "$folder"
bash runtime.sh slip.py "$k" "$v"
bash ../run_env41.sh "$d/render.py" "$k" --delivery --variant "$v" > "$folder/render.log" 2>&1
test -s "$folder/render.json"
test -s "$folder/ego.mp4"
python3 - "$k" "$v" <<'PY'
import json,sys
from pathlib import Path
key,version=sys.argv[1:];path=Path(key)/'choice.json';prev=json.loads(path.read_text())
prev.update(prior_variant=prev['variant'],variant=version,selection='phase-level surface, pressure direction and native wrist checks')
tmp=path.with_suffix('.work');tmp.write_text(json.dumps(prev,indent=2));tmp.replace(path)
PY
