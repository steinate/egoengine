"""Copy completed evaluation reports and operation videos, never assets or credentials."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--host", default="root@123.57.187.96")
    parser.add_argument("--port", default="837")
    parser.add_argument("--remote-output", default="/mnt/data/pengjiaqi/egoengine-workspace/run/robodojo-astra-ab/pilot-20261118")
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    remote = args.remote_output

    def copy(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        subprocess.run(["scp", "-q", "-P", args.port, args.host + ":" + source, str(temporary)], check=True)
        temporary.replace(target)

    for name in ["report.json", "report.md", "experiment-manifest.json", "additional-observation-harness-hashes.json",
                 "execution-environment.json", "transport-environment.json"]:
        copy(remote + "/" + name, dest / name)
    report = json.loads((dest / "report.json").read_text())
    replacements = {}
    for run in report["runs"]:
        if run["state"] != "complete":
            continue
        run_dir = dest / run["run_id"]
        for name in ["status.json", "initial-state.json", "final-state.json", "evaluator-states.jsonl"]:
            copy(remote + "/" + run["run_id"] + "/" + name, run_dir / name)
        if run.get("trace"):
            copy(run["trace"], run_dir / "l4_inspect_transcript.json")
        for video in run["videos"]:
            path = run_dir / Path(video).name
            if not path.exists():
                copy(video, path)
            replacements[video] = str(path)
    report_text = (dest / "report.md").read_text()
    data_text = (dest / "report.json").read_text()
    for source, target in replacements.items():
        report_text = report_text.replace(source, target)
        data_text = data_text.replace(source, target)
    (dest / "report.md").write_text(report_text)
    (dest / "report-local.json").write_text(data_text)
    print(json.dumps({"downloaded_video_count": len(replacements), "destination": str(dest)}))


if __name__ == "__main__":
    main()
