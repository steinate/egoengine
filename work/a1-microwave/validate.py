from probe import run, k, load
import hashlib, sys, shutil
from pathlib import Path
import numpy as np
from joints import read, write
from refine import inspect
from shoulder import humeral
from joint_axes import evaluate
from verify import run_check


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


root = run / "a1-microwave"
out = root / "final" / k
h, old, a = load()
d = dict(np.load(out / "worker.npz"))
source = read(run / "a1-recorded-camera/tasks" / k / "input.json")
base = np.load(source["worker"])
check = inspect(
    h, run, k, d, h.fk(base["local"], base["world_transform"]), a["timestamp_s"], source
)
check.update(
    sha256=sha(out / "worker.npz"),
    source_sha256=source["worker_sha256"],
    method="Native Worker right arm IK with elbow-side, camera clearance and trajectory-wide temporal constraints",
)
write(out / "check.json", check)
write(
    out / "axes.json",
    dict(
        worker=check["sha256"],
        before=evaluate(h, base["local"]),
        after=evaluate(h, d["local"]),
    ),
)
for side in "LR":
    p = root / ("skin-" + side + ".npz")
    if not p.exists():
        p.symlink_to(run / "a1-joint-replan" / p.name)
run_check(run, root, k)
verify = read(out / "verify.json")
peaks = {}
for side in "LR":
    ang = abs(humeral(h, d["local"], side))
    peaks[side] = dict(
        peak_deg=float(ang.max()),
        frame=int(ang.argmax()),
        over_90_frames=int((ang > 90).sum()),
    )
write(out / "shoulders.json", peaks)
verify["humeral_peak_deg"] = max(v["peak_deg"] for v in peaks.values())
write(out / "verify.json", verify)
for tag, prev in [
    ("tasks", run / "a1-joint-replan/review"),
    ("detail", run / "a1-slim/held/review"),
]:
    dest = root / "review" / tag / k
    dest.mkdir(parents=True, exist_ok=True)
    src = prev / tag / k
    m = read(src / "input.json")
    m.update(worker=str(out / "worker.npz"), worker_sha256=check["sha256"])
    if tag == "tasks":
        m.update(ego_mesh="right_sleeve", sleeve_start=0.40)
    write(dest / "input.json", m)
    shutil.copyfile(src / "extrinsics.npz", dest / "extrinsics.npz")
print(verify, flush=True)
