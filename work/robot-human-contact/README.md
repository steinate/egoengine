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
   functions. Contact-anchored bidirectional IK initializes the trajectory.
   The window backend uses bidirectional pose
   seeds and bounded numerical retries, so a poor initial frame is not the only
   available initialization. No frame edits.
   Native hand samples supply SDF collision Jacobians during approach, hold and
   release; inactive-hand samples move with the shared body root.
   Actual contact targets take priority over the wrist initialization. The
   source robot wrist is a motion cue, not human wrist ground truth. Contact
   costs ramp through approach/release using the same rule in every job.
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
- [GrabNet](https://github.com/otaheri/GrabNet): optional official CoarseNet and
  RefineNet inference through `grabnet_prior.py`. Requires the real pretrained
  weights; there is no random-network fallback. `prior_to_worker.py` projects
  MANO bone directions to the native Worker hand before contact fitting.
  Official weights load strictly and inference has produced 64 real candidates.
  Full task quality remains under validation.
- [HOI-Retarget](https://github.com/leggedrobotics/hoi-retarget): the new optional
  `hoi_backend.py` executes its actual Pinocchio/CasADi/IPOPT window solver,
  extending it with upright-root and Worker scene constraints. Native fitted
  thumb/index pads are exported as fixed contact frames with the source hold
  masks; wrist positions are not passed off as surface contacts. This is an
  adapted upstream solver, not an unmodified benchmark. The older
  `trajectory_qp.py` backend remains a separate Mink implementation.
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
`--motion-workers 4` runs independent whole-body jobs in four spawned CPU
processes (each owns its model, output and `solver.log`). This does not multiply
GPU rendering processes or assume four renderers fit in VRAM.
The runner does not render or publish unverified outputs.

When only refinement changes, `--reuse-preparation PREVIOUS_BATCH` reuses the
same completed contact extraction, learned priors, static fits and coarse seeds
through read-only consumption in a new output directory. It requires the exact
same cohort and matching preparation-code hashes, records every reused file's
hash, and retains static failures in the denominator. It does not reuse a
previous refined human solution. If only `solve_motion.py` or `phase_targets.py`
changed, it keeps contact/prior/grasp caches but recomputes coarse motion.
Chained reuse still requires completed stages and exact hashes. Changes to static
preparation dependencies are rejected.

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
- Geometry thresholds (8 mm penetration, 10 mm full-motion contact gap) are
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
- `cross-batch09/`: the same cohort, prioritizing contacts over wrist seeds and
  using phase-dependent contact weights. This is still the development cohort;
  repeated tuning on it is not evidence of held-out generalization.

Completed reports:

| Run | Jobs | Result |
| --- | ---: | --- |
| `all-batch06` | 90 | 66 missing expected caches, 2 extraction failures, 2 unsupported contacts, 3 failed static fits, 8 failed motion solves, 9 failed geometry checks |
| `cross-batch07` | 8 | 4 failed motion solves, 2 failed geometry checks, 2 failed static fits |
| `cross-batch08` | 8 | 4 failed motion solves, 1 failed geometry check, 2 failed static fits, 1 fit-result serialization error |
| `cross-batch09` | 8 | 6 failed motion solves, 2 failed static fits; 10/12 static grasps passed, zero complete clips passed |

None of these runs produced an accepted complete clip. Batch 06's detailed
classification is in `all-batch06-detailed-report.json`, produced separately
with the newer reporter; the original experiment results are retained.
Batch 09 demonstrates that increasing contact priority alone did not repair
the trajectory optimizer: it terminated on QP infeasibility or iteration limits
for every job that reached refinement. This branch is an experimental baseline,
not a recommended production configuration or an improvement over approved
videos. Do not scale this failure mode to the full dataset.

Read each directory's `batch.json`, `results.json`, stage logs and per-job
`verification.json`. A process exit of zero means the batch completed, not that
its motions passed. Code snapshots are authoritative for each experiment;
subsequent development must not change them. Current source adapters still do
not cover every articulated/deforming task, and no all-episode success rate or
end-to-end 4090 production throughput has been established.

The original support-root AABB can encompass a warehouse. `support_cache.py`
therefore identifies the connected horizontal faces actually hit by source
contact rays, instead of filling the whole root AABB with a table-height slab.
Full support-mesh signed distances assume closed geometry. The latest verifier
checks native-hand edges and swept vertices against open support triangles
instead of interpreting their ambiguous signed distances as penetration depth.
This fixes an invalid measurement, not the underlying motion. Rechecking parcel
episode 000003 from batch 08 still rejected 15 hand-frame rows: four with open
support intersections and eleven with contact gaps above 10 mm. The verifier
hash and limitations are recorded separately; old reports are not overwritten.

For the earlier batch 06–09 experiments, learned natural-grasp candidates were missing:
[GrabNet](https://github.com/otaheri/GrabNet) and
[GraspTTA](https://github.com/hwjiang1510/GraspTTA) provide relevant methods, but
neither pretrained model nor MANO was loaded in those experiments. Geometry and
joint bounds alone do not establish human-like motion. The official SPIDER MPC
and HOI-Retarget NLP were also not executed in those batches; their method ideas and the
actual reused ContactOpt/Mink code are distinguished above.

## Generalization contract and next integration decision

The intended reusable mapping is robot grasp region/timing → human grasp
candidates → object-frame contact fitting → bounded continuous arm motion.
Grasp candidates must be selected using the original region and scene geometry;
an unconstrained object-grasp generator can choose an unreachable opposite side.
The optional GrabNet adapter replaces the geometric grasp initialization. Its official inference
requires pretrained CoarseNet/RefineNet and MANO models.
[GOAL](https://github.com/otaheri/GOAL) is also relevant as a whole-body grasp and
approach prior, but is not a drop-in continuation model for a fixed pouring,
drawer or cloth trajectory. No GOAL model is executed here.

Task-level adapters may describe geometry/contact semantics (rigid object,
articulated link, deforming material point). They must not contain episode IDs,
hand-authored world offsets, frame numbers or copied successful human motions.
Record automatically derived episode contacts and solutions as outputs, not as
new tuned input rules. Freeze one policy, then evaluate fresh episodes across
different scenes; keep every failure in the denominator. After development on
the eight-job cohort, a separate held-out cohort is required.

The renderer is downstream of validation. Production acceptance also needs
full ego/front visual review, including camera occlusion and naturalness. No
end-to-end render throughput or production completion date is claimed until
complete clips pass. More GPUs cannot fix a systematically invalid mapping.

## Optional GrabNet + official HOI integration

Status: MANO loaded on GPU; six real Worker rig models passed independent FK
checks and 72-frame synthetic stationary-trajectory tests (12 windows total)
through the official IPOPT
solver. These are interface tests, **not six successful tasks**. The two trained
GrabNet checkpoints were obtained from the author's public demo archive and
loaded strictly; a real scene generated 64 candidates. The eight-job pretrained
run is `grabnet-batch01`; its complete videos have not passed. Batch 02 adds the
official demo's randomized object orientation sampling (and inverse transforms
of predictions), improving static fits from 3/12 to 8/12 on this development
cohort. This is not a complete-motion success rate. Batch 03 adds native finger
core repulsion, and batch 04 corrects contact-link semantics. Batch 05 reuses
batch 03 preparation and factors repeated scene constraints into shared CasADi
functions; no geometry gates are relaxed. All eight jobs remain in each report.
Batches 01–05 produced no accepted complete clips. The common solver now uses
20-frame windows, phase-aware Cartesian approach/release guidance and the same
squared residual weights as Mink. Batch 09 isolates these solver changes using
unchanged batch 03 preparation; batch 10 recomputes all eight jobs with additional
native-pad-aligned learned seeds and contact-first stance selection. Both runs
are development experiments. Batch 09 completed the marker's 547-frame motion,
but independent native-skin verification rejected 3 frames (7.335 mm maximum
penetration); that is not an accepted video. Batch 10 passed 10/12 static grasps,
but no complete clip passed. Batches 11/12 retain those two preparations and
add common velocity-feasible window initialization and automatic full-skin
collision witnesses. No task-specific exceptions or frame corrections are used;
accepted videos remain unchanged. A separately labelled solver-only ablation
uses old geometric grasps and must not be presented as GrabNet output.

The solver-only `solver-ablation03` produced no complete accepted clips: cup
and parcel trajectories hit the wall-time cap; four others were rejected by an
overly strict timestamp-uniformity check. Recorded float32 timestamps differ by
up to about 1.43 microseconds from the median interval. The adapter now retains
those timestamps and uses their actual deltas, allowing up to 0.1% quantization
variation for the upstream nominally uniform smoothness stencil. Truly irregular
timelines are still rejected explicitly. This fixes input compatibility, not
grasp quality. Limited-memory IPOPT regressed the real-scene timing and was not
kept; exact Hessians remain in use. Rejected windows stop the clip and preserve diagnostics rather than silently
returning its seed. A wall-time/iteration-limited iterate can continue only after
independent finite-value, joint-bound, source-time velocity, scene-constraint
(1e-5 tolerance) and actual active-pad (6 mm maximum) checks. Such windows are
explicitly recorded as `feasible_iterate`, with `optimality_converged=false`.
They are not solver convergence or clip acceptance. `bounded_warm_start` projects
only unpinned numerical seed frames onto the same bounds and source-time velocity
envelope; it does not change contact targets or previously accepted overlaps.
`collision_witness.py` checks all native hand vertices in each solved window and
uses 24 coverage/witness vertices per hand/frame for the constrained solve.
Objects farther than 5 cm from every seed skin vertex are omitted from that
frame's symbolic graph, but **all source objects and all hand vertices are checked
after every window**. Missed collisions add their object and vertex witnesses
before retrying. Up to
three automatic attempts are allowed if full-skin penetration exceeds the
shared visual profile (currently 8 mm).
This active-set method uses every frame and source geometry, without episode IDs.
Independent full native-skin validation
and visual review remain mandatory. JIT and limited-memory Hessian experiments
were measured and discarded because they increased runtime or regressed convergence.
An objective-only Gauss–Newton Hessian (`least_squares_hessian.py`, retained as an
explicit experiment) reduced derivative cost but stalled at curved active
constraints. The production candidate currently uses exact sparse Hessians on
that smaller active set. Full source-scene validation is never pruned.

`phase_targets.py` reanchors the retreat to the last held pose; reusing the
pickup offset at release caused discontinuities even with unchanged source robot
motion. It preserves all held object transforms and timestamps exactly.
Coarse stance search deduplicates table-projected placements, checks actual
3-D torso height, and ranks the complete fitted hand pose as well as its two pads.
An infeasible local coarse velocity step retains its bidirectional initialization
and is explicitly marked **not accepted motion**; the coupled optimizer and QA
must still satisfy all limits. Active contacts have a common ±3 mm per-axis
constraint, and converged windows receive the same independent geometric/contact
checks as budget-limited iterates. These are shared changes for every job, not
per-episode overrides. A failed window can replan one preceding stride with a
proportionally bounded budget; only a fully checked expanded result replaces that
range. This releases a trapped overlap while preserving its earlier boundary.
`window_retry_selftest.py` checks prefix preservation, initial-window lookahead,
and failure atomicity. Static fits get one common continuation retry only when the first fit fails:
resume all candidates' optimizer state, double the iteration budget and increase
contact/collision penalty weights tenfold while retaining the learned pose prior.
Acceptance gates stay identical and both attempts are recorded.
`support_witness.py` checks actual support-mesh hand edges and swept vertices;
intersections add local, outward-facing halfspaces for the affected vertices.
This covers open rails missed by a horizontal support-box proxy. The complete
independent mesh verifier remains the final check; sampled constraints alone
never establish collision freedom.
No new complete task acceptance is implied by these tests.

The official repository's
[`scripts/prepare_data.sh`](https://github.com/otaheri/GrabNet/blob/c90ce891952e251bed5fd37bf054d2272bad59ee/scripts/prepare_data.sh)
links a public Google Drive demo archive (70,888,663 bytes). Anonymous download
was verified on 2026-11-29. It contains both trained checkpoints. The main
[GRAB download page](https://grab.is.tue.mpg.de/download.php) separately requires
sign-in; the earlier claim that this was the only official channel was incorrect.
`fetch_grabnet_models.py --output "$INTEGRATION/models"` downloads the public
archive, verifies its SHA256 and both model hashes, and extracts only the two
checkpoints. It refuses to replace differing existing weights and reuses valid
files. `--archive ZIP` permits offline extraction of a previously downloaded
official archive. This does not download the full GRAB training dataset.
Keep them and `MANO_RIGHT.pkl` outside Git. `upstream-lock.json` pins the official
GrabNet, MANO implementation and HOI-Retarget commits and critical source hashes.
Clone their repositories into `INTEGRATION/upstream/{GrabNet,MANO,hoi-retarget}`
at those commits. The inference adapter uses exact chunked Torch nearest
neighbors instead of the separate Chamfer CUDA extension; it does not alter
network weights or rescale source objects.

Use a new Python 3.10 environment based on the existing data environment, with
Torch/CUDA, USD, Open3D, SciPy and a working **Pinocchio CasADi binding**.
`requirements-grabnet-extra.txt` records the added dependencies; it is not a
standalone replacement for that data environment. Preserve the original
rendering/approved-production environments. Normalize a trusted legacy MANO
pickle once with `grabnet_prior.py --mano ORIGINAL --prepare-mano NEW_DIRECTORY`;
this only converts Chumpy arrays to NumPy, recording both file hashes.

The fixed cohort remains the original eight jobs: cup on rack, marker insertion,
sandwich retrieval, left-hand Baijiu pouring, box stacking, and parcel episodes
000003/000006/000016. Use the saved `cross-task-episodes07.json` source catalog;
do not select easier replacement episodes or tune individual task branches.

```sh
# Absolute paths; each output must be a fresh directory.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="$INTEGRATION/env/bin/python"
"$PY" batch.py --run "$RUN" --output "$INTEGRATION/grabnet-batch01" \
  --catalog "$RUN/robot-human-contact-v1/cross-task-episodes07.json" \
  --data-python "$PY" --ik-python "$PY" \
  --upstream "$INTEGRATION/upstream" \
  --grabnet-models "$INTEGRATION/models" \
  --mano-model "$INTEGRATION/models/mano-numpy/MANO_RIGHT.pkl"

# Only complete, geometry-passing motions with recorded learned-prior provenance
# are eligible. Failures remain in batch results and are never called successes.
"$PY" render_triplets.py --run "$RUN" \
  --batch "$INTEGRATION/grabnet-batch01" --ffmpeg /absolute/path/to/ffmpeg \
  --output "$INTEGRATION/grabnet-review01"
```

`integration_selftest.py` checks real MANO GPU output, nearest-neighbor gradients,
missing-weight rejection, native/URDF FK and the official solver interface.
It also exercises changing native pad frames, contact-phase masks, a moving
synthetic SDF and support constraints over stitched windows. These synthetic
tests must not be counted as successful robot-task reconstructions.
`finger_collision.py` derives interior capsule sizes from the native rest skin
and adds differentiable repulsion during static fitting. Its sampled capsule
penalty supplements, and does not replace, the full finger-triangle intersection
gate. Merely enabling it does not imply every candidate passes.
`projection_selftest.py` checks both native hands' recoverable bone directions
and rigid-coordinate equivariance; it is not a natural-grasp test.

The shared policy uses 64 GrabNet candidates per contact, projects the best 16
near the robot contact region, preserves those 16 seeds, and adds 16 rigid
alignments of their native thumb/index pad pair to the robot contact pair. This
changes neither finger pose nor object scale; all 32 seeds undergo the same
contact, penetration and finger-intersection fitting/gates. The stance selector
ranks actual contact error first, using wrist/orientation seed error only as a
small tie-breaker. These changes apply to every job, with no task-name branch.
Four fingers share flexion variables; the thumb has separate bounded opposition.
Left-hand candidates reflect the object and right-hand predictions. This is
not a separately trained left-hand model. Finger pose fitting and whole-arm
trajectory solving are staged, not a jointly optimized physical hand simulator.

HOI integration fixes upright rotation and limits shared root translation/speed,
adds sampled native-hand SDF and arm/torso proxy constraints, and rejects failed
windows or budget-limited candidates that fail the independent feasibility gate. Complete-skin validation follows because proxy/sampled checks
alone cannot establish nonpenetration. Object transforms and timestamps are
never optimized. Camera matrices and render timestamps are verified against
the saved source inputs. The new review folder contains only new outputs and
must undergo ego/front visual review before any approval. It does not replace
the approved Downloads gallery.

## Visual demonstration profile (2026-11-29)

`visual_policy.py` is shared by static fitting, whole-arm constraints, collision
witnesses and independent full-frame screening. It contains no task names or
episode overrides. The user prioritizes natural, smooth, visually useful robot
reference retargeting, not exact force feasibility. Native scene penetration
up to 8 mm is eligible for visual review; solver samples target a tighter 4 mm
limit. Static fingertip surface gaps up to 4 mm and dynamic contact errors up
to 10 mm are eligible, not automatically visually approved. These are engineering
review thresholds, not anatomical or physical guarantees. Strict intersection
counts and measured depths remain in reports. Open-mesh depth is an oriented
local crossing-plane measure, not a volumetric signed distance.

Joint ranges, joint velocity limits, rigid bone lengths, zero detected finger
crossings and exact source object/time/camera remain required. Existing trajectory
smoothness objectives are retained. The profile does not authorize joint clipping,
frame edits, changing the source object motion, or silently publishing bad clips.

Failed windows can replan one previous stride with a bounded budget. Up to three
ranked geometry-derived whole-clip stances are tried automatically with the same
rule. All attempts are retained. Approach preshaping derives its aperture from
the selected native grasp, with continuous closure; it is not an episode recipe.

The fixed 8-job cohort is a development test, not proof of all-episode success.
Production batches must report all requested jobs, including unsupported inputs
and failures, and preserve original approved galleries. Changing the shared
profile invalidates cached static fits and motion; rerun those stages.

## Coupled native wrist constraint (2026-11-29)

The parcel27 candidate exposed a gap in independent-axis validation: its wrist
flexion and deviation reached 45 and -20 degrees simultaneously, while the
native palm/forearm bend peaked at 46.749 degrees. This clip is a diagnostic,
not visual approval. FK agreement and separate scalar limits did not establish
natural posture.

`wrist_limit.py` derives a palm direction from the four native MCP landmarks and
measures it against the elbow-to-wrist direction. The same 35-degree combined
bend cone is enforced in Mink initialization, in the nonlinear HOI window
constraints (including capped-iterate validation), and independently on exported
Worker bones. Per-axis wrist ranges are now +/-30 degrees flexion and +/-15
degrees deviation. These conservative demonstration settings are engineering
choices, not medical ROM claims. A neutral-palm objective and a wrist-strain
candidate cost prefer less bent wrists before reaching these limits; contact
and source-camera/time constraints remain in place. No output-angle clipping.

`wrist_selftest.py --rig PATH` checks both real Worker arms, analytic cone
Jacobians against finite differences, native FK, rejection of the previous
compound extreme, and constrained QP recovery. A source-only model without palm
landmarks must be regenerated; old cached coarse motions are invalidated.

The same audit also found a native skin export bug: `ForearmTwist01` is a
child of the fully rolled `Forearm`, and `ForearmTwist02` is its child. Adding
half-roll locally to the second helper produced approximately 1.5 times the
intended global roll. `distribute_forearm_roll` now accounts for inherited
parent rotation and derives each helper's global fraction from its rest position
along the forearm (0 and approximately 0.5 on Worker). Solved hand transforms
and bone translations are unchanged. Bilateral +/-75-degree regression tests
check these world-space helper rotations, not only the primary joint values.

## Restored working joint policy (2026-11-29)

The general pipeline inherited the broad experimental ranges from
`a1-generic-ik-v1/rule.json`, rather than the conservative working bounds in
`a1-all-anatomy/solve.py`. The wrist correction alone did not restore elbow,
forearm and finger limits. `joint_limits.json` is now the single input to grasp
projection, contact fitting, native arm model generation and exported-bone
verification. Its SHA256 is recorded with each grasp and motion. Changing it
invalidates static fits as well as motions. No task/episode overrides are used.

| Quantity | Previous generic value | Restored working value (degrees) |
| --- | --- | --- |
| Actual elbow bend | Hinge coordinate 5–140 | Geometric bone angle 30–130 |
| Forearm axial roll | ±75 | ±50 about the rest-neutral bone axis |
| Wrist flexion / deviation | Initially ±45 / ±20 | ±30 / ±15 |
| Combined native palm bend | Originally unchecked | ≤35 |
| Four-finger MCP / PIP / DIP | Shared maxima 80 / 95 / 65 | Shared maxima 68 / 85 / 65; minima 0 |
| Thumb | Three free bounded rotvec joints | CMC bounded 3D opposition, MCP/IP flexion hinges |

The old individual MCP maxima were 68/80/84/91. A shared three-angle finger
synergy uses the minimum MCP maximum so all four digits satisfy the old limits.
Thumb CMC rotvec norm is ≤66; MCP is −5–55 and IP −5–63. This thumb model is
adapted from the **experimental**, not previously approved,
`a1-all-anatomy/thumb_constraints.py`. It retains rotvec serialization but has
five effective DOFs. Distal hinge axes come from native rest bones and volar
skin, never from a task or episode. It is an asset approximation, not measured
human anatomy. Independent mesh crossing checks remain necessary.

Elbow hinge limits are calibrated against actual bone angles, accounting for
the Worker bind offset. Inactive arms may remain naturally down (0–130 elbow
angle); active arms use 30–130 for the complete clip. Current semantic shoulder
hinges and clavicle bounds are retained and documented in the JSON: old asset
Euler angles cannot be copied into these axes as if they were interchangeable.
The independent native review checks geometric elbow angle, rest-relative wrist
angles, forearm roll, finger hinge direction/bounds and four-finger agreement.
The earlier coupled wrist cone and 120 degrees/s arm velocity limit remain.

The recovered research record is preserved as `legacy_joint_range_research.json`.
It explicitly says the 45-degree wrist candidate was experimental and had not
changed the release policy. Clinical/ADL ranges are background, not guarantees
of avatar plausibility. Ryu et al. measured maxima of 54 flexion, 60 extension,
40 ulnar and 17 radial across a task battery; these are not a requirement to
allow every combination in every demonstration:
https://pubmed.ncbi.nlm.nih.gov/1861019/ . Thumb biomechanical models also show
why joint-axis representation matters, rather than bounding arbitrary rotvec
components: https://pmc.ncbi.nlm.nih.gov/articles/PMC3627365/ . Our CMC3 adapter
is not an exact implementation of that paper's anatomical model.

Validation commands (use the locked IK/torch environment):

```sh
python joint_policy_selftest.py --run /path/to/run
python wrist_selftest.py --rig /path/to/run/human41/output/worker-mocap-prior.npz
```

These exercise 100 poses per real Worker arm, exact geometric elbow endpoints,
native limit measurement, deliberately corrupted finger rotations, mirrored
thumb axes, numpy/torch agreement and finite gradients, plus the wrist cone
Jacobian and inherited-twist export. They do not substitute for full-episode
contact checks or visual inspection. Batch31 replans the unchanged 8-job cohort
from source, without reusing old grasp fits or replacing the approved gallery.

## Common complete-motion / ego review follow-up (2026-11-29)

Batch31 completed with 2/8 full geometry passes, 6/8 window failures and 12/12
static grasp passes. Visual review rejected the cup clip: its initial and middle
frames were obscured by the avatar/sleeve despite valid native joint ranges.
The marker clip retained an unnecessarily high approach elbow. These findings
are not recorded as human approval.

`motion_policy.py` now centralizes the task-independent follow-up. Robot contact
regions and all held target matrices stay exact. Outside source holds,
`neutral_transitions` blends the robot-guided path with the real rig's neutral
hand (2 s approach, 1.6 s retreat), avoiding adoption of a robot home pose near
the human camera. The common camera collision guard grows from 85 to 160 mm.
The shared root is allowed ±300 mm with a 60 mm/s translation speed envelope;
this permits gradual placement correction without loosening any anatomical
joint limits. HOI windows grow from 20 to 40 frames with a 30 s solver budget.
The solver's sampled penetration budget is 7 mm, while the independently checked
full-skin review ceiling remains the previously authorized 8 mm; static contact
and finger-crossing acceptance thresholds are unchanged. This is an experimental
common policy update, not evidence that all episodes succeed.

`motion_policy_selftest.py` checks exact hold preservation, neutral initialization
and coordinate equivariance. `window_retry_selftest.py` checks committed overlap
and failure atomicity. Full geometry and two-view visual review remain required.
Batch32 applies these changes to the same entire 8-job cohort without overrides.

`build_review.py --manifest review.json --output index.html` produces a local
review page with a single synchronized triplet video, ego/front magnification,
explicit failure rows, configuration links, browser-local whole-video comments
and exportable manual confirmations. A page with some failed jobs must show the
full requested denominator. Do not substitute older approved videos for missing
new results. `visual_status` is independent of solver/geometry status.

Batch32 exposed a shared initialization defect: linearly approaching from a
hanging hand crosses the table edge. Batch33 adds a common 120 mm support-top
clearance waypoint: lift beside the body, approach above the edge, then follow
the original grasp target; release lifts before retracting. Only non-contact
frames change. The shoulder rest is [-15, 10, 0] degrees in the calibrated
semantic joint axes. The same rule applies to every job; this is not a separate
stance or grasp override. The hold-invariance and table-clearance regression
checks run before launch. Batch32 remains preserved as a superseded experiment.

The coarse warm start may encounter an infeasible linearized proxy-recovery
constraint. It now records that frame and obtains a bounded anatomical seed
without that proxy recovery inequality. This is not an accepted trajectory:
whole-motion contact/collision solving and independent verification remain
mandatory. For the six batch33 jobs that previously produced seeds, replay with
the recovery implementation is checked array-for-array before any reuse. Failed
initializations are retried automatically under that same shared rule.

`review_frames.py` decodes an entire triplet once, sampling every 15 frames and
every frame within ±3 of contact/release boundaries. It writes separate ego and
front contact sheets plus an explicit coverage record. Sampling must never be
reported as all-frame visual approval; suspicious intervals require denser
inspection and the complete motion still receives the full-frame geometry gate.

`collect_review.py` retains every catalog entry and collects result/configuration,
source-contact and camera receipts plus the exact Worker motion for complete
candidates. It does not copy scene assets. Later recovery roots may supply a
previously missing terminal result. `render_triplets.py --include-rejected` is
an explicit diagnostic option for complete geometry-rejected candidates; the
manifest retains their geometry status and never assigns human approval.
