"""Render pending tail tasks into an isolated staging directory and promote matching clips."""

from pathlib import Path
import sys, shutil, os, json, subprocess, hashlib
from time import sleep

read = lambda p: json.loads(p.read_text())
run = Path(sys.argv[1])
d = run / "a1-joint-replan"
src = run / "a1-recorded-camera"
views = read(src / "body-view.json")


def select():
    pending = []
    active = set()
    for cmd in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            parts = cmd.read_bytes().split(b"\x00")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(b"a1-recorded-camera/render.py" in arg for arg in parts):
            active.update(
                os.fsdecode(x) for x in parts if x.startswith(os.fsencode(d / "review"))
            )

    for k in reversed(sorted(views)):
        p = d / "final" / k
        qa = read(p / "verify.json")
        if qa["reasons"]:
            continue
        kinds = ["aligned" if views[k]["full_body"] else "tasks"]
        if views[k]["full_body"] or views[k].get("eye_alternate"):
            kinds.append("eyes")
        if views[k].get("eye_alternate"):
            kinds.append("overview")
        for part in kinds:
            og = src / part / k
            rr = d / "review" / part / k
            tmp = d / "review-tail" / part / k
            if (rr / "render.json").exists() and read(rr / "render.json")["inputs"][
                0
            ] == qa["worker"]:
                continue
            if (
                (tmp / "error.log").exists()
                and (tmp / "input.json").exists()
                and read(tmp / "input.json")["worker_sha256"] == qa["worker"]
            ):
                continue
            if str(rr) in active:
                continue
            tmp.mkdir(parents=True, exist_ok=True)
            lib = d / "poses"
            lib.mkdir(exist_ok=True)
            pose = lib / (qa["worker"] + ".npz")
            if not pose.exists():
                temp = pose.with_suffix(".tail")
                shutil.copyfile(p / "worker.npz", temp)
                if hashlib.sha256(temp.read_bytes()).hexdigest() != qa["worker"]:
                    continue
                temp.replace(pose)
            m = read(og / "input.json")
            m.update(worker=str(pose), worker_sha256=qa["worker"])
            (tmp / "input.json").write_text(json.dumps(m))
            shutil.copyfile(og / "extrinsics.npz", tmp / "extrinsics.npz")
            pending.append((p, tmp, rr))
            if len(pending) >= 6:
                return pending
    return pending


while True:
    jobs = select()
    if not jobs:
        break
    subprocess.run(
        ["bash", "run_env41.sh", str(src / "render.py"), *[str(j[1]) for j in jobs]],
        cwd=run,
    )
    for p, tmp, rr in jobs:
        if not (tmp / "render.json").exists():
            continue
        qa = read(p / "verify.json")
        v = read(tmp / "render.json")
        if qa["reasons"] or v["inputs"][0] != qa["worker"]:
            continue
        rr.mkdir(parents=True, exist_ok=True)
        for name in ("input.json", "extrinsics.npz", "pair.mp4", "render.json"):
            f = rr / (name + ".tail")
            shutil.copyfile(tmp / name, f)
            f.replace(rr / name)
