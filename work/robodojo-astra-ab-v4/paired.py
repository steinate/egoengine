"""Run five alternating pairs using a successful diagnostic as the code lock."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

def read(path):
    return json.loads(path.read_text())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--diagnostic", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    diag = read(args.diagnostic / "status.json")
    if not diag["valid"] or diag["scored"] or not diag["official_result"]["details"]["0"]["success"]:
        raise SystemExit("Successful diagnostic required.")
    scripts = Path(__file__).resolve().parent
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    conditions = ["no_demo", "human_ego"]
    runs = [(p, c, f'{diag["run_id"]}_p{p:02d}_{c}') for p in range(1, 6)
            for c in (conditions if p % 2 else reversed(conditions))]
    manifest = {"code_sha256":diag["code_sha256"], "diagnostic":diag["run_id"], "runs":runs,
                "layout":0, "seed":0, "model_calls":100, "env_steps":1050}
    protocol = out / "protocol.json"
    serialized = json.dumps(manifest, indent=2)
    if protocol.exists() and protocol.read_text() != serialized:
        raise SystemExit("Protocol differs from existing run.")
    protocol.write_text(serialized)
    audit = []
    for pair, condition, name in runs:
        for fname, expected in diag["code_sha256"].items():
            if hashlib.sha256((scripts/fname).read_bytes()).hexdigest() != expected:
                raise SystemExit(f"Harness changed: {fname}")
        folder = out/name
        if not (folder/"status.json").exists():
            subprocess.run([sys.executable, str(scripts/"run_one.py"), "--workspace", str(args.workspace),
                            "--output",str(folder),"--run-id",name,"--condition",condition,"--scored"],check=True)
        status = read(folder/"status.json")
        if not status["valid"]:
            raise SystemExit(f"Invalid run, inspect {folder}")
        init = read(folder/"initial-state.json")
        ref = read(args.diagnostic/"initial-state.json")
        for key in ("objects","joint_position"):
            if init[key] != ref[key]:
                raise SystemExit(f"Mismatch in initial {key} for {name}")
        trace = read(next((folder/"traces").rglob("l4_inspect_transcript.json")))
        videos = sorted(str(p) for p in Path(status["official_directory"]).rglob("*.mp4"))
        if len(videos) != 3:
            raise SystemExit(f"Missing camera recording for {name}")
        audit.append(dict(pair=pair,condition=condition,run_id=name,
                          success=status["official_result"]["details"]["0"]["success"],
                          calls=status["total_model_calls"], termination=trace["termination_reason"],
                          last_action=trace["transcript"][-1]["arguments"], hindsight=trace["hindsight"],
                          videos=videos))
        (out/"results.json").write_text(json.dumps(audit,indent=2))
if __name__ == "__main__":
    main()
