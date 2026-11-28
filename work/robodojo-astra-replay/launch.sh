#!/usr/bin/env bash
set -euo pipefail
: "${EGOENGINE_WORKSPACE:?}" "${REPLAY_TRACE:?}"
run_id="${1:?replay run ID}"
out="${2:?new output directory}"
mkdir "$out"
scripts="$(cd "$(dirname "$0")" && pwd)"
frozen="$EGOENGINE_WORKSPACE/egoengine/work/robodojo-astra-ab-v4"
bootstrap="$out/bootstrap"
mkdir "$bootstrap"
ln -s "$scripts/replay.py" "$bootstrap/replay.py"
for name in rgb_grasp.py policy_bridge.py; do ln -s "$frozen/$name" "$bootstrap/$name"; done
sed 's/from policy_bridge import install/from replay import install/' "$frozen/evaluate.py" > "$bootstrap/evaluate.py"
sed 's/^port=19663$/port=19673/' "$frozen/run_episode.sh" > "$bootstrap/run_episode.sh"
grep -q 'from replay import install' "$bootstrap/evaluate.py"
grep -q '^port=19673$' "$bootstrap/run_episode.sh"
sha256sum "$REPLAY_TRACE" > "$out/source.sha256"
exec bash "$bootstrap/run_episode.sh" recorded_controls_replay "$run_id" "$out"
