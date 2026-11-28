#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for k in "$@"; do
  if [[ ! -s "$k/complete.json" ]]; then
    bash ../../run_env41.sh "$PWD/render_robot.py" "$k" > "$k/render.log" 2>&1
  fi
  echo "$k" 
done
