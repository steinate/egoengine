#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="${EGOENGINE_WORKSPACE:-$(cd "$scripts/../../.." && pwd)}"
source "$workspace/RoboDojo/deployment/activate.sh"
export PYTHONPATH="$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab"
export PYTHONUNBUFFERED=1 OMNI_KIT_ALLOW_ROOT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export EVAL_NUM=1 ROBODOJO_NUM_ENVS=1 ROBODOJO_UNTILED_CAMERAS=0 ROBODOJO_PATH_TRACING=1
export L4_INSPECT_PLANNER=astra L4_INSPECT_MODEL=gpt-6-astra L4_INSPECT_REASONING_EFFORT=medium
export L4_INSPECT_MAX_LLM_CALLS=100 L4_INSPECT_KEEP_ALL_IMAGES=0 L4_INSPECT_IMAGE_HORIZON=2
export L4_INSPECT_DEPTH=off L4_INSPECT_USE_RECIPE=1 L4_INSPECT_HARD_TIMEOUT_S=240
unset ROBODOJO_ENABLE_METRIC_DEPTH L4_INSPECT_PRIOR_TRANSCRIPT L4_INSPECT_PRIOR_NOTE
export CODEX_AB_CONDITION="$1" ROBODOJO_RUN_ID="$2" CODEX_AB_RUN_DIR="$3"
export CODEX_AB_BRIDGE_URL="http://127.0.0.1:19652/decision"
export L4_INSPECT_TRACE_DIR="$CODEX_AB_RUN_DIR/traces"
export CODEX_AB_SMOKE="${CODEX_AB_SMOKE:-0}"
mkdir -p "$L4_INSPECT_TRACE_DIR"
export PATH="$workspace/egoengine/work/robodojo-human/media-bin:$PATH"
cd "$ROBODOJO_ROOT"
port=19653
.runtime/policy-env/bin/python XPolicyLab/setup_policy_server.py \
 --config_path XPolicyLab/policy/GPT_6_Astra_Direct_EEF/deploy.yml --protocol ws \
 --overrides port="$port" host=127.0.0.1 bench_name=RoboDojo task_name=sort_nesting_dolls_by_size \
 ckpt_name=no-checkpoint env_cfg_type=arx_x5 seed=0 policy_name=GPT_6_Astra_Direct_EEF action_type=joint \
 >"$CODEX_AB_RUN_DIR/policy-server.log" 2>&1 &
policy_pid=$!
trap 'kill "$policy_pid" 2>/dev/null || true' EXIT
python - "$port" "$policy_pid" <<'PY'
import os,socket,sys,time
port,pid=map(int,sys.argv[1:])
for _ in range(45):
    os.kill(pid,0)
    try:
        with socket.create_connection(("127.0.0.1",port),timeout=1):break
    except OSError:time.sleep(1)
else:raise SystemExit("Official no-op policy server unavailable")
PY
python -u "$scripts/evaluate.py" \
 --task_name sort_nesting_dolls_by_size --env_cfg_type arx_x5 --num_envs 1 \
 --enable_cameras --headless --device_id 0 \
 --policy_name GPT_6_Astra_Direct_EEF --port "$port" --host 127.0.0.1 --protocol ws \
 --additional_info "codex_ab_v3_$CODEX_AB_CONDITION" --seed 0 \
 --kit_args "--portable-root $ROBODOJO_ROOT/.runtime/kit --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/app/asyncRendering=false --/app/asyncRenderingLowLatency=false" \
 >"$CODEX_AB_RUN_DIR/simulator.log" 2>&1
