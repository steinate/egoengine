# RoboDojo Astra + Human ego paired evaluation

**Superseded for new runs:** use [the V2 event-grounded harness](../robodojo-astra-ab-v2/README.md).
V1 is retained to reproduce the discontinued pilot and its two completed episodes.
The next incomplete episode was stopped for a protocol revision, not counted as a
policy failure. Do not pool V1 and V2 success rates.

This harness runs the official `sort_nesting_dolls_by_size` task through
`GPT_6_Astra_Direct_EEF` on Isaac Sim 5.1. The upstream task, reset, observation
builder, Cartesian planner, interpolation, action accounting, and reward checker
are unchanged. Only inference transport is replaced with locally authenticated
Codex CLI running **`gpt-6-astra`**, medium reasoning.

This is a **Codex-transport A/B experiment**, not an exact reproduction of the
RoboDojo leaderboard's Responses API stack. Each decision is a fresh ephemeral
Codex invocation containing the visible official dialogue. Hidden reasoning is
not carried across invocations. Tool calls are serialized through a structured
JSON schema and reconstructed before the official policy handles them.

## Locked experiment

- Five pairs, ten scored episodes on official saved layout 0, policy seed 0.
- Condition order alternates between pairs. No prompt adjustment after scoring.
- Official 1,050 action-step limit; 100 model calls; public task recipe enabled.
- Both conditions retain the last two observation image turns.
- `no_demo`: official RGB observations and proprioception only.
- `human_ego`: the same input plus 36 chronological frames of the previously
  successful Worker demonstration, at 1 fps and including the final frame.
  The demonstration is reattached each decision, outside the observation horizon.
- No demonstration joint commands, object coordinates, evaluator state, or
  privileged scene-query tools enter the policy request.
- Codex shell, browser, apps, image-generation, and agent tools are disabled;
  unexpected tool events invalidate the call. Authentication stays on the host.
- Each run starts a fresh official environment and fresh policy conversation.
- Infrastructure errors are invalid episodes, not task failures. The matrix
  stops for investigation; task failures are never selectively retried.
- Audit actual reset object and robot poses in addition to seed/layout equality.
  Numerical tolerances are declared in `experiment-manifest.json` before scoring.
- Report raw successes and Wilson intervals. Five repetitions of one scene do
  not establish generalization to other layouts or a reliable population effect.

## Files

- `evaluate.py`: stdlib-only bootstrap; defers policy imports until Kit starts.
  Importing numpy/torch before AppLauncher can preload an incompatible conda
  `libstdc++`, so preserve this ordering.
- `policy_bridge.py`: inference injection and evaluator-only state snapshots.
- `codex_bridge.py`: loopback HTTP service, image attachments, Codex CLI execution,
  structured action conversion, request and response auditing.
- `run_episode.sh`: official no-op policy server and simulator launcher.
- `run_matrix.py`: predeclared run order, source hashes, official-result collection.
- `summarize.py`: official success aggregation, scene matching, video and failure index.
- `test_bridge.py`: mocked tests of baseline/demo isolation and action conversion.
- `audit_inputs.py`: verifies every completed saved request, input isolation,
  identical system/action schema, and initial image differences across pairs.
- `watch_report.py`: refreshes reports after each completed episode.
- `collect_delivery.py`: downloads reports and original operation videos with
  atomic file replacement; never downloads simulator assets or credentials.

## Run on the existing deployment

All server files live below `/mnt/data/pengjiaqi/egoengine-workspace` (`W`).
`W/RoboDojo` must already have its official runtime, assets and XPolicyLab checkout.
`W/egoengine` contains these scripts. No runtime or asset download is performed
by this harness.

The local host needs an authenticated Codex CLI and Python 3. The inference bridge
uses only the Python standard library; the optional image audit uses Pillow.
Local ffmpeg is only needed for inspecting or making comparison videos.

1. Extract the approved successful ego video's frames once using the deployed
   ffmpeg: select source indices `0,25,...,850,870` from the 25 fps, 871-frame video.
   Put the JPEGs in `demonstration/` with a `manifest.json` recording source-video
   SHA256, source frame, `time_s`, `file`, and SHA256 per JPEG. Copy these small
   files to a local artifact directory; do not copy credentials to the server.
2. Check `codex login status` locally and confirm that exact `gpt-6-astra` is
   available. Run the bridge locally, keeping its terminal alive:

   ```bash
   python3 codex_bridge.py --root /absolute/local/artifact-directory
   ```

3. In another local terminal, keep the authenticated SSH tunnel alive:

   ```bash
   ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 \
     -o ServerAliveCountMax=3 -p 837 -N \
     -R 127.0.0.1:19642:127.0.0.1:19641 root@123.57.187.96
   ```

4. On the server, verify `curl http://127.0.0.1:19642/health`. Run an unscored
   `CODEX_AB_SMOKE=1 bash run_episode.sh smoke UNIQUE_ID /absolute/smoke-output`
   before starting the matrix. It deliberately gives up and is **not** a score.
5. Place the same demonstration manifest in the matrix output directory, then:

   ```bash
   W=/mnt/data/pengjiaqi/egoengine-workspace
   python3 -u "$W/egoengine/work/robodojo-astra-ab/run_matrix.py" \
     --workspace "$W" --output "$W/run/robodojo-astra-ab/pilot-20261118"
   ```

   Run IDs are currently fixed for this registered experiment. For a new
   experiment change them before launch, use a new output directory, and retain
   the new manifest. Never overwrite previous scored calls or results.

6. After completion, run `summarize.py --output <matrix-output>`. Copy only the
   report, requested videos and audit records for review. The bridge's local
   `calls/<run_id>/<turn>/` holds exact prompts, attachment references, action
   responses, latency and CLI usage. Server `traces/` holds official transcripts.
   Keep both records together for a complete inference audit.

7. On the local host, audit all completed policy calls and collect finished runs:

   ```bash
   python3 audit_inputs.py --root /absolute/local/artifact-directory
   python3 collect_delivery.py --destination /absolute/local/artifact-directory/delivery
   ```

   `execution-environment.json` records installed package versions and the GPU.
   `transport-environment.json` records the actual local CLI version and bridge
   source hash. Image hashes need not be identical between resets: the report
   records initial RGB differences separately from exact object/joint pose checks.

The policy never receives the `evaluator-states.jsonl`, `initial-state.json`, or
`final-state.json` files. They are used only after inference to explain outcomes
and verify matching. Initial `official_success_flags=true` means an active valid
environment; only final official `_result.json` is the success authority.

## Test

```bash
python3 -m unittest discover -s work/robodojo-astra-ab -p 'test_*.py'
```
