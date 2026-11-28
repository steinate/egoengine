"""Claim complete stages across Isaac workers; group views of the same task when possible."""

from pathlib import Path
import json, os, subprocess, time, sys

root = Path(__file__).resolve().parent
lane = sys.argv[1]
run = root.parent
queue = root if len(sys.argv) < 3 else root / sys.argv[2]
while True:
    jobs = []
    for f in sorted(
        (queue / "review").glob("*/*/input.json"),
        key=lambda p: (p.parent.name, p.parent.parent.name),
    ):
        d = f.parent
        if (
            not (d / "extrinsics.npz").exists()
            or (d / "render.json").exists()
            or (d / "error.log").exists()
        ):
            continue
        try:
            (d / "claim").mkdir()
        except FileExistsError:
            continue
        jobs.append(d)
        if len(jobs) >= 6:
            break
    if not jobs:
        if (queue / "generation-done").exists():
            break
        time.sleep(3)
        continue
    with (root / ("lane-" + lane + "-" + str(time.time_ns()) + ".log")).open("w") as f:
        subprocess.run(
            ["bash", run / "run_env41.sh", root / "render.py", *jobs],
            cwd=run,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    for d in jobs:
        if not (d / "render.json").exists() and not (d / "error.log").exists():
            (d / "error.log").write_text("Isaac process exited before encoding.")
        (d / "claim").rmdir()
