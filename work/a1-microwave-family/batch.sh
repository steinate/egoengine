#!/usr/bin/env bash
set -euo pipefail
name=$1
shift
dr="$PWD/a1-microwave-family"
printf '%s\n' "$@" | xargs -P 3 -n 2 bash a1-hoi-refinement/runtime.sh "$dr/stage.py"
keys=()
while (( $# ));do keys+=("$1");shift 2;done
printf '%s\n' "${keys[@]}" | xargs -P 3 -n 1 bash a1-hoi-refinement/runtime.sh "$dr/sight.py" after > "$dr/sight-$name.log" 2>&1 &
pid=$!
views=()
for k in "${keys[@]}"; do
    for d in "$dr"/review/*/"$k"; do views+=("$d");done
done
bash run_env41.sh "$PWD/a1-microwave/render.py" "${views[@]}" > "$dr/render-$name.log" 2>&1
for d in "${views[@]}"; do test -s "$d/render.json"; test ! -s "$d/error.log";done
wait "$pid"
