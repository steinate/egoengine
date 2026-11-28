"""Sequential, predeclared 5-pair Codex A/B evaluation. Stop on infrastructure failure."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.workspace.resolve(), args.output.resolve()
    scripts = Path(__file__).resolve().parent
    repo = root / "RoboDojo"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for pair in range(1, 6):
        conditions = ["no_demo", "human_ego"] if pair % 2 else ["human_ego", "no_demo"]
        for condition in conditions:
            records.append({"pair": pair, "condition": condition,
                            "run_id": f"astra_ab_20261118_p{pair:02d}_{condition}"})
    tracked = [repo / "task/RoboDojo/tasks/sort_nesting_dolls_by_size.py",
               repo / "task/RoboDojo/config/sort_nesting_dolls_by_size.yml",
               repo / "task/RoboDojo/config/sort_nesting_dolls_by_size_random.yml"]
    tracked += sorted((repo / "XPolicyLab/policy/GPT_6_Astra_Direct_EEF").rglob("*.py"))
    tracked += sorted((repo / "XPolicyLab/policy/GPT_6_Astra_Direct_EEF").rglob("*.md"))
    tracked += sorted((repo / "env/robot_manager").rglob("*.py"))
    tracked += sorted((repo / "Assets/Eval_Layout/RoboDojo/arx_x5/0").rglob("*sort_nesting*"))
    tracked += sorted(scripts.glob("*.py")) + sorted(scripts.glob("*.sh"))
    hashes = {str(p.relative_to(root)): sha(p) for p in tracked if p.is_file()}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "task": "sort_nesting_dolls_by_size",
        "model": "gpt-6-astra", "transport": "authenticated local Codex CLI",
        "isaac_sim": "5.1", "reasoning_effort": "medium", "seed": 0, "layout": 0,
        "step_limit": 1050, "model_call_limit": 100, "image_horizon": 2,
        "public_task_recipe": True, "demo": json.loads((out / "demonstration/manifest.json").read_text()),
        "scene_audit_tolerance": {"max_position_error_m": 0.0001,
                                  "max_quaternion_component_error": 0.001,
                                  "max_joint_error_rad": 0.0001},
        "interpretation": "Repeated stochastic model trials on one fixed layout; not cross-layout generalization or a leaderboard replication.",
        "protocol_difference": "Official EEF policy and planner; each Codex call reconstructs visible dialogue with structured JSON tool serialization. No persistent hidden reasoning. Demo frames attached each call.",
        "revisions": {str(p.relative_to(root)): subprocess.check_output(
            ["git", "-C", str(p), "rev-parse", "HEAD"], text=True).strip()
                      for p in [repo, repo / "XPolicyLab", root / "egoengine"]},
        "source_hashes": hashes, "runs": records,
        "exclusions": "Startup, transport, malformed infrastructure, or mismatched initial-state runs are invalid, not scored task failures; no selective task-failure retries.",
    }
    manifest_path = out / "experiment-manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        assert old["source_hashes"] == hashes, "Code changed after protocol lock"
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    for record in records:
        folder = out / record["run_id"]
        status_path = folder / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if status["valid"]:
                continue
            raise SystemExit(f"Invalid previous run requires explicit audit: {folder}")
        for name, expected in hashes.items():
            assert sha(root / name) == expected, f"Changed source: {name}"
        with urllib.request.urlopen("http://127.0.0.1:19642/health", timeout=10) as response:
            assert json.load(response)["ready"]
        folder.mkdir(exist_ok=False)
        print("START", record, flush=True)
        started = datetime.now(timezone.utc).isoformat()
        env = dict(os.environ, EGOENGINE_WORKSPACE=str(root), CODEX_AB_SMOKE="0")
        with (folder / "launcher.log").open("w") as stream:
            proc = subprocess.run(["bash", str(scripts / "run_episode.sh"), record["condition"],
                                   record["run_id"], str(folder)], env=env, stdout=stream, stderr=subprocess.STDOUT)
        official_dir = (repo / "eval_result/RoboDojo/sort_nesting_dolls_by_size/GPT_6_Astra_Direct_EEF/arx_x5" /
                        ("0_codex_ab_" + record["condition"]) / record["run_id"])
        results = official_dir / "_result.json"
        traces = list((folder / "traces").rglob("*.json"))
        infrastructure = []
        for p in traces:
            try:
                trace = json.loads(p.read_text())
                if trace.get("failure_kind") == "infrastructure":
                    infrastructure.append(str(p))
            except (ValueError, AttributeError):
                pass
        valid = proc.returncode == 0 and results.exists() and not infrastructure
        status = {**record, "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "returncode": proc.returncode, "official_directory": str(official_dir), "valid": valid,
                  "infrastructure_traces": infrastructure,
                  "official_result": json.loads(results.read_text()) if results.exists() else None}
        status_path.write_text(json.dumps(status, indent=2))
        print("END", json.dumps(status), flush=True)
        if not valid:
            raise SystemExit("Stopped on invalid run; do not count as capability failure")
    print("ALL_TEN_EPISODES_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
