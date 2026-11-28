"""Run one official episode and label diagnostic vs scored outcomes explicitly."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--workspace", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--run-id", required=True)
parser.add_argument("--condition", choices=["no_demo", "human_ego"], required=True)
parser.add_argument("--scored", action="store_true")
args = parser.parse_args()
scripts = Path(__file__).resolve().parent
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
assert not (out / "run-manifest.json").exists(), "Use a new run ID/output; do not overwrite results"
started = datetime.now(timezone.utc).isoformat()
manifest = {"run_id": args.run_id, "condition": args.condition, "scored": args.scored,
            "purpose": "scored paired evaluation" if args.scored else "unscored harness validation",
            "started_utc": started, "layout": 0, "seed": 0, "environment_step_limit": 1050,
            "total_model_call_limit": 100, "model_calls_include": ["plan", "act", "verify"],
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(scripts.iterdir()) if p.suffix in (".py", ".sh")}}
(out / "run-manifest.json").write_text(json.dumps(manifest, indent=2))
env = dict(os.environ, EGOENGINE_WORKSPACE=str(args.workspace.resolve()), CODEX_AB_SMOKE="0")
with (out / "launcher.log").open("w") as stream:
    result = subprocess.run(["bash", str(scripts / "run_episode.sh"), args.condition, args.run_id, str(out)],
                            env=env, stdout=stream, stderr=subprocess.STDOUT)
official = (args.workspace / "RoboDojo/eval_result/RoboDojo/sort_nesting_dolls_by_size/GPT_6_Astra_Direct_EEF/arx_x5" /
            ("0_codex_ab_v3_" + args.condition) / args.run_id)
path = official / "_result.json"
result_data = json.loads(path.read_text()) if path.exists() else None
traces = list((out / "traces").rglob("l4_inspect_transcript.json"))
trace = json.loads(traces[0].read_text()) if len(traces) == 1 else {}
progress_file = out / "harness-progress.jsonl"
progress = [json.loads(line) for line in progress_file.read_text().splitlines()] if progress_file.exists() else []
status = {**manifest, "finished_utc": datetime.now(timezone.utc).isoformat(), "returncode": result.returncode,
          "valid": result.returncode == 0 and result_data is not None and trace.get("failure_kind") != "infrastructure",
          "official_directory": str(official), "official_result": result_data,
          "control_requests": trace.get("llm_calls"),
          "total_model_calls": max((p.get("total_model_calls", 0) for p in progress), default=0),
          "verified_event_ids": progress[-1].get("completed_event_ids", []) if progress else [],
          "termination_reason": trace.get("termination_reason"), "error_message": trace.get("error_message")}
(out / "status.json").write_text(json.dumps(status, indent=2))
print(json.dumps(status), flush=True)
