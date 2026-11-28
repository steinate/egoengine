"""Apply sparse angular corrections to the calibrated exterior-neck grasp."""

import hashlib, sys
from pathlib import Path
import numpy as np
from joints import Rig, read, write, exp, logrot, geo, measure
from replan import axis, euler, D, limit_vector
from refine import inspect


def project(r, base, caps):
    r = r.copy()
    for n in range(360):
        v = logrot(base.T @ r)
        r = base @ exp(limit_vector(v, caps[0] * D))
        peak = 0.0
        for lag, cap in ((1, caps[1]), (15, caps[2])):
            for phase in (0, 1):
                i = np.arange(len(r) - lag)
                i = i[(i // lag) % 2 == phase]
                j = i + lag
                v = logrot(r[i].swapaxes(1, 2) @ r[j])
                size = np.linalg.norm(v, axis=1)
                excess = np.maximum(0, size - cap * D)
                peak = max(peak, max(excess, default=0))
                if excess.max(initial=0) < 0.000002:
                    continue
                ii = excess > 0
                i = i[ii]
                j = j[ii]
                delta = v[ii] * (0.5 * excess[ii] / size[ii])[:, None]
                r[i] = r[i] @ exp(delta)
                r[j] = r[j] @ exp(-delta)
        if peak < 0.00001:
            break
    return r


def solve(run, root, k):
    from check_vessel import check
    from quality import Human

    src = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    h = Rig(run)
    d = dict(np.load(src["worker"]))
    old = d["local"]
    l = old.copy()
    g = h.fk(old, d["world_transform"])
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    before, _ = measure(h, l, t)
    for j in np.flatnonzero((before > h.cap).any(1)):
        l[:, j, :3, :3] = project(l[:, j, :3, :3], h.rest[j, :3, :3], h.cap[j])
        if h.names[j].endswith("Clavicle"):
            child = h.idx(h.names[j][:2] + "Upperarm")
            r = (
                l[:, j, :3, :3].swapaxes(1, 2)
                @ old[:, j, :3, :3]
                @ old[:, child, :3, :3]
            )
            l[:, child, :3, :3] = project(r, h.rest[child, :3, :3], h.cap[child])
    d["local"] = l
    dr = root / "final" / k
    dr.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dr / "worker.npz", **d)
    ck = inspect(h, run, k, d, g, t, src)
    ck.update(
        method="project local angular increments around registered exterior grasp",
        source_sha256=src["worker_sha256"],
        sha256=hashlib.sha256((dr / "worker.npz").read_bytes()).hexdigest(),
    )
    write(dr / "check.json", ck)
    write(dr / "source.json", src)
    check(Human(), k, dr.parent)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    root = Path(sys.argv[2])
    for key in sys.argv[3:]:
        solve(run, root, key)
