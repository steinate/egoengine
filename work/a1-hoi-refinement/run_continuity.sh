#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
d=$PWD
for k in "$@"; do
  tag="$k-continuous"
  until test -s "$tag/motion.json"; do sleep 3; done
  bash runtime.sh continuity_check.py "$k" > "$tag/verification.log" 2>&1
  bash ../run_env41.sh "$d/render.py" "$k" --delivery --variant continuous > "$tag/render.log" 2>&1
  echo "ENCODED $k"
done
