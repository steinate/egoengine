#!/usr/bin/env bash
set -u
d=$(cd "$(dirname "$0")" && pwd)
cd "$d"
for key in "$@"; do
  while [[ ! -s "$key-contact/interaction.json" ]]; do sleep 4; done
  if [[ "$key" = heat_the_food_in_the_microwave ]]; then
    while [[ ! -s "$key-lateral/interaction.json" ]]; do sleep 4; done
  fi
  bash runtime.sh publish.py "$key" > "$key/publish.log" 2>&1 || { tail -10 "$key/publish.log"; continue; }
  variant=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["variant"])' "$key/choice.json")
  out="$key-$variant"
  if [[ ! -s "$out/render.json" ]]; then
    bash ../run_env41.sh "$d/render.py" "$key" --delivery --variant "$variant" > "$out/render.log" 2>&1 || { tail -10 "$out/render.log"; continue; }
  fi
  echo "PUBLISHED $key $variant"
done
