set -eu
k="$1";v="$2"; r="$PWD"; s=L; obj=pot
bash a1-hoi-refinement/runtime.sh "$r/a1-grasp-side/code/check.py" "$r" "$k" "$obj" "$s" "pour-$v"
bash a1-hoi-refinement/runtime.sh "$r/a1-pour-grip/code/promote.py" "$r" "$k" "$v"
python3 "$r/a1-grasp-side/code/prepare_render.py" "$r" "pour-$v" "$k"
bash a1-hoi-refinement/runtime.sh "$r/a1-pour-grip/code/detail.py" "$r" "$k" "$v"
for view in tasks detail; do bash run_env41.sh "$r/a1-grasp-side/render.py" "$r/a1-grasp-side/pour-$v/review/$view/$k" > "$r/a1-pour-grip/render-$v-$view.log" 2>&1 & done
wait
test -e "$r/a1-grasp-side/pour-$v/review/tasks/$k/render.json" && test -e "$r/a1-grasp-side/pour-$v/review/detail/$k/render.json"
