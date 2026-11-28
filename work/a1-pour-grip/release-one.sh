set -eu
run="$(pwd)"; k="$1"; v="$2"; side=L; obj=pot
case "$k" in *right*) side=R;; esac
case "$k" in *Baijiu*) obj=liquors;; esac
bash a1-hoi-refinement/runtime.sh "$run/a1-grasp-side/code/check.py" "$run" "$k" "$obj" "$side" "pour-$v"
bash a1-hoi-refinement/runtime.sh "$run/a1-pour-grip/code/promote.py" "$run" "$k" "$v"
python3 "$run/a1-grasp-side/code/prepare_render.py" "$run" "pour-$v" "$k"
bash run_env41.sh "$run/a1-grasp-side/render.py" "$run/a1-grasp-side/pour-$v/review/tasks/$k"
