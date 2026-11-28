"""Smooth residual excursions in bounded native coordinates, including humeral rotation."""

from pathlib import Path
import sys, hashlib, traceback
import numpy as np
from joints import Rig, read, write, exp, logrot, geo, measure
from replan import temporal, axis, euler, D, limit_vector, FINGERS
from refine import inspect
from remedy_batch import promote
from verify import run_check
from shoulder import humeral
from joint_axes import evaluate


def shoulder_r(r, v, axis_v):
    R = exp(v)
    q = __import__("scipy").spatial.transform.Rotation.from_matrix(R).as_quat()
    ang = (2 * np.arctan2(q[:, :3] @ axis_v, q[:, 3]) + np.pi) % (2 * np.pi) - np.pi
    d = np.clip(ang, -89.75 * D, 89.75 * D) - ang
    return R @ exp(d[:, None] * axis_v)


def restore(h, l, side, affected):
    s = 1 if side == "R" else -1
    for name in (
        "Clavicle",
        "Upperarm",
        "Forearm",
        "Hand",
        *(d + str(i) for d in FINGERS for i in (1, 2, 3)),
    ):
        j = h.idx(side + "_" + name)
        r = h.rest[j, :3, :3]
        if j not in affected:
            continue
        base = r.T @ l[:, j, :3, :3]
        lo = None
        if name == "Upperarm":
            x = logrot(base)
            bone = h.rest[h.idx(side + "_Forearm"), :3, 3]
            bone = bone / np.linalg.norm(bone)
            make = lambda v: shoulder_r(r, limit_vector(v, 154.96 * D), bone)
        elif name == "Forearm":
            x = euler(base, "XYZ")[:, :2]
            lo = [3, -81]
            hi = [143, 81]
            make = lambda q: axis(0, q[:, 0]) @ axis(1, q[:, 1])
        elif name == "Clavicle":
            x = euler(base, "XZY")[:, :2]
            lo = [-10, -24]
            hi = [38, 24]
            make = lambda q: axis(0, q[:, 0]) @ axis(2, q[:, 1])
        elif name == "Hand":
            x = euler(base, "YXZ")
            lo = [-45, -21, -41]
            hi = [45, 21, 41]
            make = lambda q: axis(1, q[:, 0]) @ axis(0, q[:, 1]) @ axis(2, q[:, 2])
        elif name == "Thumb1":
            x = euler(base, "XYZ") * [1, s, s]
            lo = [-55, -69, -55]
            hi = [55, 69, 82]
            make = (
                lambda q: axis(0, q[:, 0]) @ axis(1, s * q[:, 1]) @ axis(2, s * q[:, 2])
            )
        elif name.endswith("1"):
            x = euler(base, "XYZ")[:, [0, 2]] * [1, s]
            lo = [-20, -4]
            hi = [20, 94]
            make = lambda q: axis(0, q[:, 0]) @ axis(2, s * q[:, 1])
        else:
            x = euler(base, "ZYX")[:, :1] * s
            lo = [-3]
            hi = [100 if name.endswith("2") else 82]
            make = lambda q: axis(2, s * q[:, 0])
        if lo is not None:
            x = np.clip(x, np.array(lo) * D, np.array(hi) * D)
        for _ in range(4):
            a = geo(make(x))
            x *= np.minimum(1, (h.cap[j, 0] - 0.02) / np.maximum(a, 1e-8))[:, None]
        x = temporal(x, make, *h.cap[j, 1:])
        l[:, j, :3, :3] = r @ make(x)


def polish(run, root, k):
    h = Rig(run)
    m = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    orig = dict(np.load(m["worker"]))
    ref = h.fk(orig["local"], orig["world_transform"])
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    dr = root / "final" / k
    src = root / "upperarm/final" / k
    if not (src / "verify.json").exists():
        src = dr
    d = dict(np.load(src / "worker.npz"))
    l = d["local"]
    sc, _ = measure(h, l, t)
    axes = evaluate(h, l)
    affected = set(np.flatnonzero((sc > h.cap + 0.04).any(1))) | {
        h.idx(j) for j, v in axes.items() if v["max_excess_deg"] > 0.09
    }
    for side in "LR":
        if abs(humeral(h, l, side)).max() > 90:
            affected.add(h.idx(side + "_Upperarm"))
        restore(h, l, side, affected)
    dst = root / "polished/final" / k
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "worker.npz", **d)
    ck = inspect(h, run, k, d, ref, t, m)
    ck.update(
        method="native-axis, whole-arm and grasp-constrained replanning",
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((dst / "worker.npz").read_bytes()).hexdigest(),
    )
    write(dst / "check.json", ck)
    run_check(run, root / "polished", k)
    qa = read(dst / "verify.json")
    if k.startswith("pour_redwine_"):
        from check_vessel import check
        from quality import Human

        write(dst / "source.json", m)
        check(Human(), k, dst.parent)
        cc = read(dst / "skin-check.json")["after"]
        if cc["peak_inside_mm"] > 3 or cc["opposed_fraction"] < 0.97:
            qa["reasons"].append("exterior neck contact")
    qa["humeral_peak_deg"] = max(abs(humeral(h, l, s)).max() for s in "LR")
    if qa["humeral_peak_deg"] > 90.02:
        qa["reasons"].append("humeral twist")
    if max(x["max_excess_deg"] for x in evaluate(h, l).values()) > 0.10:
        qa["reasons"].append("native component limits")
    write(dst / "verify.json", qa)
    if ck["limits_ok"] and qa["humeral_peak_deg"] <= 90.02:
        promote(dst, dr)
    print(k, qa["reasons"], qa["humeral_peak_deg"], flush=True)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    root = run / "a1-joint-replan"
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    for k in sys.argv[2:]:
        try:
            polish(run, root, k)
        except Exception:
            traceback.print_exc()
