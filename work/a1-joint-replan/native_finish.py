"""Eliminate off-axis finger excursions left by the rotation-space smoothing."""

from pathlib import Path
import sys, hashlib, traceback
import numpy as np
from joints import Rig, read, write, measure, geo
from replan import euler, axis, temporal, D
from refine import inspect
from remedy_batch import promote
from verify import run_check
from joint_axes import evaluate


def enforce(run, root, k):
    m = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    dr = root / "final" / k
    h = Rig(run)
    d = dict(np.load(dr / "worker.npz"))
    original = dict(np.load(m["worker"]))
    l = d["local"]
    aa = evaluate(h, l)
    bad = [s for s, v in aa.items() if v["max_excess_deg"] > 0.095]
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    restored = []
    for s in bad:
        j = h.idx(s)
        typ = s[2:]
        sgn = 1 if s[0] == "R" else -1
        r = h.rest[j, :3, :3]
        if not typ.endswith("1"):
            raise ValueError("unexpected native excursion " + s)
        thumb = typ == "Thumb1"
        x = euler(r.T @ l[:, j, :3, :3], "XYZ") * np.array([1, sgn, sgn])
        x = np.clip(
            x,
            np.array([-55, -69, -55] if thumb else [-20, 0, -4]) * D,
            np.array([55, 69, 82] if thumb else [20, 0, 94]) * D,
        )

        def make(q):
            return axis(0, q[:, 0]) @ axis(1, q[:, 1] * sgn) @ axis(2, q[:, 2] * sgn)

        for _ in range(4):
            ang = geo(make(x))
            x *= np.minimum(1, (h.cap[j, 0] - 0.02) / np.maximum(ang, 1e-7))[:, None]
        x = temporal(x, make, *h.cap[j, 1:])
        l[:, j, :3, :3] = r @ make(x)
        restored.append(s)
    if not restored:
        return
    target = root / "native"
    dest = target / "final" / k
    dest.mkdir(parents=True, exist_ok=True)
    ref = h.fk(original["local"], original["world_transform"])
    ck = inspect(h, run, k, d, ref, t, m)
    np.savez_compressed(dest / "worker.npz", **d)
    ck.update(
        method=read(dr / "check.json")["method"],
        native_axis_projection=restored,
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((dest / "worker.npz").read_bytes()).hexdigest(),
    )
    write(dest / "check.json", ck)
    if max(v["max_excess_deg"] for v in evaluate(h, l).values()) > 0.10:
        raise ValueError(k + " projection")
    run_check(run, target, k)
    qa = read(dest / "verify.json")
    if k.startswith("pour_redwine_"):
        from check_vessel import check
        from quality import Human

        write(dest / "source.json", m)
        check(Human(), k, dest.parent)
        cc = read(dest / "skin-check.json")["after"]
        if cc["peak_inside_mm"] > 3 or cc["opposed_fraction"] < 0.97:
            qa["reasons"].append("exterior neck contact")
            write(dest / "verify.json", qa)
    if ck["limits_ok"]:
        promote(dest, dr)
    print(k, qa["reasons"], flush=True)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    root = run / "a1-joint-replan"
    keys = sys.argv[2:] or sorted(
        p.parent.name for p in (root / "final").glob("*/verify.json")
    )
    for k in keys:
        try:
            enforce(run, root, k)
        except Exception:
            traceback.print_exc()
