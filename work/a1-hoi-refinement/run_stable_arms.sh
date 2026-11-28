#!/usr/bin/env bash
# Rebuild one paired episode from the immediately preceding reviewed Worker pose.
set -euo pipefail
cd "$(dirname "$0")"
key=${1:?published task required}
run() { bash runtime.sh "$@"; }
case "$key" in
    open_the_microwave_right_arm_part1)
        source_variant=surface-grip
        variant=stable-grasp
        front=after
        run stable_grasp.py "$key"
        ;;
    open_the_microwave_from_scratch)
        source_variant=surface-grip
        variant=stable-residual
        front=residual
        run stable_grasp.py "$key" --candidate-only
        run stability_select.py "$key"
        run stability_guard.py "$key"
        run stability_guard.py "$key" --final
        run stability_guard.py "$key" --residual
        ;;
    close_the_package|close_the_pot)
        run stable_grasp.py "$key"
        run stability_project.py "$key"
        front=final
        if [[ "$key" == close_the_package ]]; then
            source_variant=surface-pads
            variant=stable-guard
            run stability_guard.py "$key"
        else
            source_variant=surface-top
            variant=stable-final
            run stability_guard.py "$key" --final
        fi
        ;;
    *) echo "没有这项任务的稳定性基线" >&2; exit 2 ;;
esac
run verify_stability.py "$key" "$variant"
run surface_probe.py "$key" "$variant" --isolated --before-variant "$source_variant"
bash render_motion_set.sh "$key" "$variant"
bash render_stability_front.sh "$key" "$source_variant" before
bash render_stability_front.sh "$key" "$variant" "$front"
