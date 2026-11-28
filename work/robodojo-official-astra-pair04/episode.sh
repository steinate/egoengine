#!/usr/bin/env bash
set -euo pipefail
run_id=${1:?run id required}
[[ "$run_id" =~ ^(capture|trial)[0-9]{3}_(human_ego|no_demo)$ ]]
workspace=/mnt/data/pengjiaqi/egoengine-workspace
root="$workspace/run/official-astra-pair04"
out="$root/$run_id"
mkdir "$out"
source "$workspace/RoboDojo/deployment/activate.sh"
cd "$ROBODOJO_ROOT"
export PYTHONPATH="$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab"
export PYTHONUNBUFFERED=1 OMNI_KIT_ALLOW_ROOT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export EVAL_NUM=1 ROBODOJO_NUM_ENVS=1 ROBODOJO_UNTILED_CAMERAS=0 ROBODOJO_PATH_TRACING=1
export L4_INSPECT_PLANNER=astra L4_INSPECT_MODEL=gpt-6-astra L4_INSPECT_REASONING_EFFORT=medium
export L4_INSPECT_MAX_LLM_CALLS=100 L4_INSPECT_KEEP_ALL_IMAGES=0 L4_INSPECT_IMAGE_HORIZON=2
export L4_INSPECT_DEPTH=off L4_INSPECT_USE_RECIPE=1 L4_INSPECT_HARD_TIMEOUT_S=90
export L4_INSPECT_ACTION_TYPE=joint ROBODOJO_ACTION_TYPE=joint
unset ROBODOJO_ENABLE_METRIC_DEPTH L4_INSPECT_PRIOR_TRANSCRIPT L4_INSPECT_PRIOR_NOTE
export L4_INSPECT_BASE_URL="http://127.0.0.1:${PAIR_PORT:-19742}/$run_id"
export L4_INSPECT_API_KEY_ENV=PAIR_RELAY_TOKEN
PAIR_RELAY_TOKEN=$(cat "$root/relay.key")
export PAIR_RELAY_TOKEN
export ROBODOJO_RUN_ID="$run_id" L4_INSPECT_TRACE_DIR="$out/traces"
mkdir "$L4_INSPECT_TRACE_DIR"
export PATH="$workspace/egoengine/work/robodojo-human/media-bin:$PATH"
layout="Assets/Eval_Layout/RoboDojo/arx_x5/0/sort_nesting_dolls_by_size_0.json"
git rev-parse HEAD > "$out/robodojo.rev"
git -C XPolicyLab rev-parse HEAD > "$out/harness.rev"
git -C XPolicyLab diff --exit-code HEAD -- policy/GPT_6_Astra_Direct_EEF utils/openai_responses.py
git diff --exit-code HEAD -- task/RoboDojo src/eval_client env_cfg
sha256sum "$layout" > "$out/layout.sha256"
port=19743
.runtime/policy-env/bin/python XPolicyLab/setup_policy_server.py \
 --config_path XPolicyLab/policy/GPT_6_Astra_Direct_EEF/deploy.yml --protocol ws \
 --overrides port="$port" host=127.0.0.1 bench_name=RoboDojo task_name=sort_nesting_dolls_by_size \
 ckpt_name=no-checkpoint env_cfg_type=arx_x5 seed=0 policy_name=GPT_6_Astra_Direct_EEF action_type=joint \
 >"$out/policy-server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
python - "$port" "$pid" <<'PY'
import os,socket,sys,time
port,pid=map(int,sys.argv[1:])
for _ in range(45):
    os.kill(pid,0)
    try:
        with socket.create_connection(("127.0.0.1",port),timeout=1): break
    except OSError: time.sleep(1)
else: raise SystemExit("Policy server unavailable")
PY
python -u src/eval_client/main.py \
 --task_name sort_nesting_dolls_by_size --env_cfg_type arx_x5 --num_envs 1 \
 --enable_cameras --headless --device_id 0 --policy_name GPT_6_Astra_Direct_EEF \
 --port "$port" --host 127.0.0.1 --protocol ws --additional_info official_astra_pair04 --seed 0 \
 --kit_args "--portable-root $ROBODOJO_ROOT/.runtime/kit --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/app/asyncRendering=false --/app/asyncRenderingLowLatency=false" \
 >"$out/simulator.log" 2>&1
