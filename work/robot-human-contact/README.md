# Robot-reference contact retargeting (experimental)

This is an isolated, source-only pipeline. It does not load approved human
motions, old hand recipes, per-episode grip offsets, or manually labelled grasp
frames. Do not replace the approved gallery with its outputs automatically.

## Scope and method

1. Read the original robot replay, measured gripper opening, object transforms,
   surface fields, timestamp sequence and official camera calibration.
2. Recover the two opposed contact patches near the **robot's demonstrated grasp
   region**. A common geometry-derived patch radius permits human contacts to
   move within that region; the selected surface points are saved and checked
   against the source region. Follow their material coordinates while the object moves. Robot jaw
   meshes in the cached replays are closed even when recorded openings differ;
   a common morphology adapter corrects their separation and midplane.
3. Fit the native Worker skin to those patches using deterministic multistart
   optimization. Four non-thumb fingers share three flexion variables. Thumb
   opposition is optimized separately. Joint bounds, surface penetration and
   fingertip contact enter the objective; triangle intersections are checked.
   The scene-aware extension also penalizes supports and other objects at sampled
   hold frames. Full-frame validation remains mandatory; sampling is not a proof.
4. Jointly rank grasp candidates and whole-clip stances with the same native-arm
   Mink model and limits for both hands and all jobs.
   A finite search initializes one upright body placement for the entire clip.
   The window refinement then jointly optimizes both active arms and a shared
   bounded root translation, with source-time velocity and smoothness terms.
   Approach follows the robot reference; hold follows object-local contact;
   retreat follows the source robot and finger closure uses common smooth phase
   functions. Contact-anchored bidirectional IK initializes the bounded temporal
   pass initializes the trajectory. The window backend uses bidirectional pose
   seeds with a global velocity-bound projection, so a poor initial frame cannot
   simply propagate through a causal filter. No frame edits.
   Native hand samples supply SDF collision Jacobians during approach, hold and
   release; inactive-hand samples move with the shared body root.
5. Independently check complete native-skin trajectories, source hashes, exact
   official cameras, time, bone lengths, contact gaps and scene penetration.
   Geometry passing is **not** visual approval or physical force validation.

Task identifiers only route files. They do not select tuned poses or solver
branches. A robot morphology adapter and an avatar skin adapter are reusable
requirements; a new embodiment needs those adapters once. Two jaw contacts do
not uniquely determine a human five-finger grasp: the shared finger prior makes
this ambiguity explicit instead of importing a previous successful episode.

## What is actually reused

- [ContactOpt](https://github.com/facebookresearch/ContactOpt): four official
  differentiable capsule-contact functions are included, with their MIT license.
  `contactopt-source.json` records the source hash and the exact Torch K=1 nearest
  neighbor adapter. The learned network and full MANO optimizer are **not** run.
- [Mink](https://github.com/kevinzakka/mink): actual bounded differential IK and
  collision-avoidance QP. DAQP initializes poses; overlapping trajectory windows
  use official Mink QP blocks with OSQP. Native arm export checks MuJoCo FK.
  `collision_limit.py` adds recovery from initially penetrating poses using the
  official distance Jacobian; the dependency installation is unchanged.
- [SPIDER](https://github.com/facebookresearch/spider): researched for sampling
  MPC and contact-aware physical retargeting. Its official MPC is **not connected
  to this Worker pipeline**; do not label these outputs as SPIDER results.
- [HOI-Retarget](https://github.com/leggedrobotics/hoi-retarget): researched its
  object-centric contact constraints and windowed trajectory NLP. The official
  Pinocchio/CasADi optimizer has not been integrated. `trajectory_qp.py` adapts
  the window principle to Mink, with velocity constraints and second/third
  difference penalties. This is our adapter, not the official HOI-Retarget NLP.
- [Contact-rich kinematic retargeting](https://github.com/lakshmipathyarjun6/kinematic-motion-retargeting):
  relevant contact-area transfer, but its Maya plugin is not the runtime here.

## Run without episode-specific intervention

All output directories must be new. A job failure is recorded and does not
silently reuse an old successful human motion.

```sh
# RUN is the existing server run directory. Use absolute paths in production.
python catalog.py --run "$RUN" --output "$OUT/catalog.json"
python extract_contacts.py --catalog "$OUT/catalog.json" --output "$OUT/contacts"
python support_cache.py --contacts "$OUT/contacts" --output "$OUT/supports"
python fit_grasp.py --run "$RUN" --contacts "$OUT/contacts" \
  --support-cache "$OUT/supports" --output "$OUT/grasps"
# Use the isolated Mink environment for the next two commands.
python solve_motion.py --run "$RUN" --contacts "$OUT/contacts" \
  --grasps "$OUT/grasps" --support-cache "$OUT/supports" --output "$OUT/motion"
python whole_body.py --run "$RUN" --contacts "$OUT/contacts" \
  --grasps "$OUT/grasps" --motion "$OUT/motion" --output "$OUT/refined-motion" --window
# Return to the data environment (Open3D / USD).
python verify_motion.py --run "$RUN" --contacts "$OUT/contacts" --motion "$OUT/refined-motion"
```

Extraction needs USD, NumPy and SciPy. Hand fitting also needs Torch/CUDA.
Arm solving uses the versions pinned in `requirements-ik.lock.txt`.
Keep one GPU fitting process initially: the 32 candidate grasps are already
batched. Measure peak memory and complete-clip throughput before increasing
concurrency. Static fit timings are not end-to-end rendering throughput.

For unattended jobs, `batch.py` snapshots code, records hashes, runs stages in
dependency order, and preserves per-job failures. `--shard-index` and
`--shard-count` split the selected manifest deterministically; assign a different
`CUDA_VISIBLE_DEVICES` and output directory to each worker. Use `--catalog` for
other episodes instead of the existing review catalog. Window refinement is on
by default; `--coarse-only` is for diagnostics. `results.json` includes every
selected job, including missing caches, unsupported contacts, and failed solves.
The runner does not render or publish unverified outputs.

`episode_catalog.py --task LABEL --sources REPLAY_DIR ... --output NEW_DIR`
builds fresh rigid surface caches and official camera calibration directly from
source replays. It reuses the existing USD/Open3D field builder. Task labels do
not affect geometry or IK. It verifies constant relative mesh transforms and
rejects deformation/articulation that requires a different input adapter.

`selftest.py contact` checks ContactOpt adapter values and gradients;
`selftest.py native --run RUN` checks both arm models against native FK over 200
random poses. `selftest.py trajectory` checks overlapping-window tracking and
velocity bounds; `selftest.py collision` checks recovery from an initially
penetrating seed. `selftest.py hand_surface` checks native-hand sample collision
recovery through the Mink Jacobian interface. These tests do not establish visual quality.

## Current limitations and acceptance

- Current input adapter covers cached rigid surfaces and lift2 robot references.
  Articulated links and deforming cloth need explicit per-frame geometry adapters;
  lack of their caches must be reported, not replaced by a rigid proxy silently.
- Geometry thresholds (4 mm penetration, 10 mm full-motion contact gap) are
  engineering debug gates, not guarantees of human naturalness or stable force
  closure. Static fit has an 8 mm contact-patch gate.
- Torso/arm collision is currently approximate; native full-arm/inter-arm surface
  verification and visibility review remain necessary.
- Fixed object motion is replay. Contact realism is checked geometrically; this
  does not demonstrate the hand alone can physically drive the object.
- No success rate over all episodes has been established. A cross-task pilot
  is useful evidence, not a guarantee for arbitrary unseen scenes.

Keep every job's input hashes, contact events, hand fit, joint parameters, Worker
trajectory, calibration, diagnostic report and exact code revision. A failure
must remain visible in the batch manifest. Only separately reviewed videos may
be promoted, and previously approved outputs remain untouched.

## Experiment records (2026-11-29)

These are research diagnostics, not approved production videos. Preserve the
approved gallery. The source review catalog contains 90 task variants; expected
cache paths were present for 24. Contact extraction produced 20 usable inputs,
two no-contact cases, and two errors. Missing caches do not prove the underlying
published data are unavailable.

The first target-only batch passed 33/33 static grasp checks but failed full
motion checks. Static pass counts must never be reported as clip success. The
three independent parcel episodes 000003, 000006 and 000016 also exposed failures;
no manually corrected episode was used as a donor or substituted for them.

Server experiment directory: `RUN/robot-human-contact-v1/`.

- `all-batch06/`: full catalog attempt with common scene-aware fitting, stronger
  wrist orientation, source-surface support proxies and whole-body refinement.
- `cross-batch07/`: fixed eight-job cohort across six task types, including the
  three parcel episodes; adds pose-seed projection and optimizer scaling fixes.
- `cross-batch08/`: the same cohort, adding native-hand surface constraints and
  geometry-derived contact patches. It saves its own immutable code snapshot.

Read each directory's `batch.json`, `results.json`, stage logs and per-job
`verification.json`. A process exit of zero means the batch completed, not that
its motions passed. Code snapshots are authoritative for each experiment;
subsequent development must not change them. Current source adapters still do
not cover every articulated/deforming task, and no all-episode success rate or
end-to-end 4090 production throughput has been established.

The original support-root AABB can encompass a warehouse. `support_cache.py`
therefore identifies the connected horizontal faces actually hit by source
contact rays, instead of filling the whole root AABB with a table-height slab.
Full support-mesh signed distances assume closed geometry; open scene meshes
require additional topology/triangle-intersection verification before acceptance.

Learned natural-grasp candidates remain an important missing component:
[GrabNet](https://github.com/otaheri/GrabNet) and
[GraspTTA](https://github.com/hwjiang1510/GraspTTA) provide relevant methods, but
neither pretrained model nor MANO is loaded in this experiment. Geometry and
joint bounds alone do not establish human-like motion. The official SPIDER MPC
and HOI-Retarget NLP are also not executed here; their method ideas and the
actual reused ContactOpt/Mink code are distinguished above.
