# Task-level native Worker IK — parcel pilot

This is an isolated experiment based on `human-ego-review-20261128`. It never
writes to the approved gallery or its motion files. The goal is a reasonable
human demonstration using one task policy across episodes, not exact dynamic
reproduction or hand-tuned perfection for a single clip.

## Policy and scope

`rule.json` plus the versioned Python sources define the shared task policy.
There are no episode-specific joint angles, frame corrections, grasp offsets or
camera overrides. Episode IDs select inputs only. Per-episode `config.json`
records **computed outputs**, not a new manually tuned policy.

For the initial package_2 padded parcel / left-hand task:

1. Read the robot's demonstrated finger contact region, object poses, timestamps,
   gripper state and official head camera from the episode export.
2. Fit opposed thumb/finger surface patches in that same region using native
   Worker skin, finger limits, an object SDF and finger-intersection rejection.
3. Choose a constant upright root and hand orientation by the same bounded
   search for every episode; keep the inactive arm at the body side.
4. Solve the native clavicle, shoulder, elbow, forearm and wrist with Mink/DAQP.
   Use one lift-then-reach approach, joint limits, per-source-frame velocity
   bounds, temporal posture guidance and torso/belt collision proxies.
5. Replay unmodified object states. Render official head and a fixed, level front
   view; compare against the original robot video.

A task adapter must reject unsupported contact sequences or assets instead of
silently substituting an unrelated grasp. This pilot does not yet cover all
object types, task families, or unseen geometry. The three pilot episodes are
**development examples**, not an independent held-out generalization benchmark.

## Methods actually executed

- Mink 1.4.0 and MuJoCo provide constrained kinematic IK and Jacobians.
- Native skin contact optimization adapts the surface-contact objective idea
  from ContactOpt. It does not execute ContactOpt's MANO prediction network.
- Reference-relative targets and temporal residual constraints are informed by
  SPIDER. This implementation does not run SPIDER's physical controller.
- Isaac Sim 4.1 renders the original scene. Object replay is not proof that the
  hand can physically support the object with friction and force closure.

## Offline batch

All paths below refer to existing files on the deployment server. No asset
transfer or download is required. Use a new output directory for every run.

```sh
RUN=/mnt/data/pengjiaqi/egoengine-workspace/run
EXP="$RUN/a1-generic-ik-v1"
python3 "$EXP/run_batch.py" \
  --run "$RUN" --output "$EXP/new-batch" \
  --prepare-python /mnt/data/ganwanshui/miniconda3/envs/simbox/bin/python \
  --ik-python "$EXP/env/bin/python"
```

The launcher snapshots all source files and rule hashes into `new-batch/code`.
It refuses to overwrite an existing output. `requirements.lock.txt` records the
IK environment; preparation uses the existing Torch environment. Input hashes
are checked before and after solving. Native skin, rig, SDF, original replay
stage and official camera arrays are required; see `prepare.py` for explicit
input paths. These licensed/private binary inputs remain outside Git.

`batch.json`, each `human/config.json` and `human/verification.json` record
constraint diagnostics and provenance. Numeric failures remain failures; visual
review is separate. Inspect especially contact onset/lift, visible penetration,
loss of grasp, finger crossing, torso entry, or sudden elbow/wrist changes. Minor
surface errors should not lead to episode-specific patches. Improve a shared
rule when a recurring defect is found, then run the same batch again.

Render full views with the preserved renderer:

```sh
bash "$RUN/run_env41.sh" "$RUN/a1-camera-release/render.py" \
  "$EXP/new-batch/episode_000003/human/ego" \
  "$EXP/new-batch/episode_000003/human/front"
# Repeat the same two paths for each selected episode in the same invocation.
"$EXP/env/bin/python" "$EXP/compose.py" --run "$RUN" --output "$EXP/new-batch"
```

Composition requires every render receipt to match motion and camera hashes,
frame counts and timestamp checks. Keep this experiment in an independent review
page; no old approval transfers automatically to a new render.

## Development checkpoint (trial11)

The same policy was executed on episodes 000003, 000006 and 000016. Independent
verification confirms unchanged scene/object inputs, timestamps and official
camera matrices. Native bone lengths are preserved, roots are stationary and
no digit intersections were detected. Arm proxy clearance is positive in all
three clips after fixing MuJoCo collision masks (zero masks had caused Mink to
exclude the requested pairs; construction now fails if requested pairs are not active).

Surface-contact and hand/belt checks still reject this checkpoint. Do not label
it physically validated or promote it into the approved gallery. Full videos
are for a separate visual assessment of task-level reasonableness. This is an
experimental shared solver, not a completed production conversion of 90 tasks.

### Camera safety revision (trial13)

Trial11 was visually rejected: the sleeve crossed the official camera during
lift in episode 000003. The common model now includes a camera safety sphere
against upper arm, forearm and wrist (seven active collision pairs total). It
follows the original per-frame camera translation via a MuJoCo mocap body;
rendered camera matrices are unchanged. This avoids treating tiny recorded
camera movements as perfectly stationary. The three-episode solve and check
completed in about 63 seconds with cached grasp candidates on this server;
this is not an end-to-end rendering benchmark.

Use `render_batch.py --run ... --output ...` with the IK Python to render all
selected views, validate every receipt, and compose triplets. The wrapper pins
the preserved renderer and skin-binding hashes. `review_page.py` makes an
independent self-contained HTML from downloaded per-episode triplets and
configs. Neither script updates the original gallery.
