set -u
cd /mnt/data/pengjiaqi/egoengine-workspace/run || exit 1
d=$PWD/a1-grasp-side
for v in "pour_redwine_right_arm decanter R" "stack_the_boxes_left_right pick_object_right1 R" "sort_the_rubbish_1l2r pick_object_left L" "store_the_toothbrushes_part2 tooth_paste R"; do
  set -- $v
  (bash a1-hoi-refinement/runtime.sh "$d/code/surface.py" "$PWD" "$@" fit surface && bash a1-hoi-refinement/runtime.sh "$d/code/check.py" "$PWD" "$@" surface) >"$d/surface-$1.log" 2>&1 &
done
wait
