# Demonstration-grounded RoboDojo harness v2

V1 attached a demonstration but did not preserve its event sequence or check
whether the policy followed it. V2 separates **video interpretation, execution,
and visual completion review**. The official RoboDojo task configuration,
Cartesian control interface, physics, 1,050-step limit and success checker remain
unchanged. Authentication still stays in the local Codex CLI; exact model:
`gpt-6-astra`, medium reasoning.

## What changes

1. One planning call interprets chronological video frames at approximately 2 fps.
   It creates an ordered list of grasp-release events with frame/time evidence,
   object identity, observed hand, grasp/transport description, temporary vs final
   placement and relative destination. Repeated manipulations of the same object
   are separate events. No world-coordinate or expert-action data are supplied.
2. The actor receives the entire persistent plan, the active event, its focused
   reference frames, current official RGB/proprioception and recent dialogue.
   Each action identifies the event, object, phase and reference evidence.
3. Deterministic checks reject skipped events, mismatched object IDs and missing
   reference evidence. Changing the working arm requires a recorded recovery or
   parking reason; recovery cannot skip an intermediate staging event.
4. After release/retreat, a separate Astra call reviews current RGB observations
   against the event. The actor cannot advance the event by asserting success.
   Planning failures without a new observation do not trigger a false completion
   review. Reviews are guidance only; the official checker decides task success.
5. **All actual model calls share one limit of 100**, including planning, action
   proposals, rejected proposals and visual reviews. A harness-generated budget
   stop is explicitly labelled and is not presented as a model-generated answer.

The control condition uses the same planning/tracking/review code, but builds its
plan from the initial robot observations and task description, without reference
images. Both conditions get the same official embodiment information. This is a
new experiment; its results must not be pooled with V1. It tests a video-derived
plan with execution tracking, not merely raw video attachment.

## Example discovered in the current demonstration

The unscored parser test identified: middle doll → largest doll with the left hand
to temporary staging → the same largest doll with the right hand to its final
position → second-largest → second-smallest → smallest → return home. The repeated
largest-doll events are important: a single direct cross-table carry omits the
demonstrated relay. **This sequence is model output, not hardcoded execution data.**
Each episode interprets the video independently.

## Deployment

Server workspace: `/mnt/data/pengjiaqi/egoengine-workspace`.
Code: `egoengine/work/robodojo-astra-ab-v2`.
Official environment: existing `RoboDojo` Isaac Sim 5.1 deployment.

Local artifact root needs `demonstration/manifest.json` and its JPEGs. The manifest
lists `file`, source-frame index, `time_s`, SHA256 per image, and video SHA256.
The current sample uses source frames nearest every 0.5 s, plus final frame 870,
from the existing 871-frame, 25 fps Worker ego video. No new assets are downloaded.

Keep these two local commands running:

```bash
python3 codex_bridge.py --root /absolute/local/v2-artifact-directory
ssh -p 837 -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 \
  -R 127.0.0.1:19652:127.0.0.1:19651 root@123.57.187.96
```

On the server, verify the forwarded `/health` endpoint and run a fresh episode:

```bash
W=/mnt/data/pengjiaqi/egoengine-workspace
python3 "$W/egoengine/work/robodojo-astra-ab-v2/run_one.py" \
  --workspace "$W" --output "$W/run/robodojo-astra-ab/v2-20261118/validation-human" \
  --run-id astra_v2_validation_human_ego --condition human_ego
```

This is explicitly **unscored validation** unless `--scored` is passed. Always use
a new run ID and output directory. Before a new scored batch, declare and lock its
pair order and source hashes; do not tune the prompts based on scored outcomes.

Local `runs/<run_id>/plan.json`, `state.json`, `model-calls/` and `control-requests/`
record exact prompts, image hashes, decisions, reviews, progress and model usage.
Server `demo-plan.json` and `harness-progress.jsonl` mirror the event plan/progress;
the standard official traces and videos remain in the official output directory.
`status.json` distinguishes scored/diagnostic, infrastructure validity, official
success, control requests and actual total model calls. Do not interpret early
active-environment success flags as an achieved task.

After the episode exits, collect only results and operation videos:

```bash
python3 collect_validation.py \
  --local-root /absolute/local/v2-artifact-directory \
  --run-id astra_v2_validation_human_ego \
  --remote-output /mnt/data/pengjiaqi/egoengine-workspace/run/robodojo-astra-ab/v2-20261118/validation-human
```

The delivery contains all three official robot camera videos, the official result,
raw transcript, evaluator-only state records, and an event audit mapping reference
time intervals to actual executed robot-video frame ranges. These are different
timelines: equal playback timestamps do not imply corresponding task stages.
An RGB-approved intermediate event is not an official task success.

For a visual comparison (requires local FFmpeg and Pillow):

```bash
python3 render_comparison.py --audit /absolute/delivery/event-audit.json \
  --reference /absolute/path/to/human-ego-full.mp4
```

This compares attempted events at their original playback speed and holds the
shorter side's last frame. It is stage-aligned, not time-synchronized. The complete
uncut robot recordings are also retained.

## Validation on 2026-11-18

`astra_v2_validation_human_ego` completed as an **unscored diagnostic failure**.
All 96 actual model calls received verified reference images: 71 for the initial
interpretation and 8 relevant frames per action/review. The first three events
passed independent RGB review, including left-hand temporary staging followed by
right-hand regrasp of the largest doll. Event 4 slipped/toppled; the model voluntarily
called `give_up`. Events 5–7 were not executed. Counts: 1 interpretation, 92 actor
calls, 3 reviews; 701 environment steps. The official checker returned false.

This establishes that the event-following path runs in simulation; it does not
establish full-task success or a success-rate improvement. The next unresolved
execution issue is RGB-based grasp alignment and recovery. No expert coordinates
were inserted and no official task/checker files were modified to obtain this result.

## Checks

```bash
python3 -m unittest discover -s work/robodojo-astra-ab-v2 -p 'test_*.py'
```

Tests cover repeated-object staging, skipped-event/wrong-arm rejection and the
requirement for independent completion approval. The video interpretation probe
and simulator rollout are additional integration checks. Neither the model's
plan nor the local visual reviewer is a guarantee of correct physical execution.
