"""Run the contact-aware Worker refit on a registered InternData-A1 episode."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--baseline-audit", type=Path, required=True,
                        help="The JSON review of the registered Worker episodes")
    parser.add_argument("--task", action="append", required=True)
    args = parser.parse_args()
    run = args.run_root.resolve()
    source = Path(__file__).resolve().parents[1] / "work" / "a1-contact-refit"
    audit = json.loads(args.baseline_audit.read_text())
    targets = {row["key"] for row in audit["tasks"]}
    registered = json.loads((run / "a1-grasp-audit-1126" / "batch.json").read_text())
    targets.intersection_update(row["key"] for row in registered)
    for key in args.task:
        if key not in targets:
            parser.error(f"No registered episode and baseline audit for {key}")
    dest = run / "a1-contact-refit"
    dest.mkdir(exist_ok=True)
    # A new run may start after an earlier task has already been staged here.
    # Never replace a different baseline behind already-solved motion.
    target_audit = dest / "baseline.json"
    if target_audit.exists() and json.loads(target_audit.read_text()) != audit:
        parser.error(f"The deployment already uses a different baseline at {target_audit}")
    if not target_audit.exists():
        shutil.copyfile(args.baseline_audit, target_audit)
    for name in ("solve.py", "arms.py", "auditgeom.py", "offline.sh", "rules.json", "polish.py"):
        target = dest / name
        if target.exists() and target.read_bytes() != (source / name).read_bytes():
            parser.error(f"The deployment has a different solver at {target}")
        if not target.exists():
            shutil.copyfile(source / name, target)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    solved = set()
    with subprocess.Popen(
        ["bash", dest / "offline.sh", dest / "solve.py", *args.task],
        cwd=dest, env=env, stdout=subprocess.PIPE, text=True,
    ) as process:
        for line in process.stdout:
            print(line, end="")
            if line.startswith("SOLVED "):
                solved.add(line.strip().split(maxsplit=1)[1])
        if process.wait() or solved != set(args.task):
            raise RuntimeError(f"Unfinished Worker solves: {sorted(set(args.task) - solved)}")
    for key in args.task:
        config = json.loads((dest / "candidates" / key / "config.json").read_text())
        if config["key"] != key:
            raise RuntimeError(f"Missing solved motion for {key}")
    cmd = ("from polish import process,read,run; import sys; wanted=set(sys.argv[1:]); "
           "[process(r, True) for r in read(run/'a1-grasp-audit-1126/batch.json') if r['key'] in wanted]")
    subprocess.run(["bash", dest / "offline.sh", "-c", cmd, *args.task], cwd=dest, env=env, check=True)


if __name__ == "__main__":
    main()
