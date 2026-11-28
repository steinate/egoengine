#!/usr/bin/env bash
set -eu
key=$1
run=$(pwd)
project=${A1_SORT_WORK:-$run/a1-sort-grasps}
for step in assess stage clearance opposed framing; do
    bash a1-hoi-refinement/runtime.sh "$project/$step.py" "$key"
done
