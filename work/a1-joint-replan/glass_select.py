"""Join exterior-safe palm and digit solutions at a continuously varying blend weight."""

from pathlib import Path
import sys, hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from joints import Rig, read, write, exp, measure
from refine import inspect
from blend import coordinates
from polish import restore
from verify import run_check, windows
from remedy_batch import promote
from shoulder import humeral
from joint_axes import evaluate


def pick(run, root, k):
    from quality import ArmSkin, Human, tensor, HERE
    from check_vessel import check
    from vessel_geometry import Exterior

    h = Human()
    rig = Rig(run)
    m = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    original = dict(np.load(m["worker"]))
    first = dict(np.load(root / "palm/final" / k / "worker.npz"))
    second = np.load(root / "special/final" / k / "worker.npz")["local"]
    base = first["local"]
    n = len(base)
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    ref = rig.fk(original["local"], original["world_transform"])
    dr = HERE / k / "objects/decanter"
    T = np.load(dr / "field.npz")["T"]
    Tt = tensor(T)
    ext = Exterior(np.load(dr / "tri.npz")["tri"], T[0, 2, :3])
    trs = coordinates(rig, base, second, "R")

    def interp(a):
        out = base.copy()
        for j, r, u, v, seq in trs:
            fac = a[:, None] if np.ndim(a) else a
            out[:, j, :3, :3] = r @ (
                Rotation.from_euler(seq, u + v * fac).as_matrix()
                if seq
                else exp(v * fac)
            )
        return out

    ev = windows(m)[0]
    hold = (np.arange(n) >= ev.get("begin", ev.get("start", 0))) & (
        np.arange(n) < ev.get("end", ev.get("end_exclusive", n))
    )

    def metrics(l):
        arm = ArmSkin(h, "R", l, first["world_transform"], True)
        depth = []
        opposed = []
        gr = [
            np.flatnonzero(np.isin(arm.dom, arm.js[4 + i * 3 : 7 + i * 3]))
            for i in range(5)
        ]
        for ix in np.array_split(np.arange(n), 26):
            p, _ = arm.vertices(ix)
            loc = (p - Tt[ix, None, :3, 3]) @ Tt[ix, :3, :3]
            dist = ext.distance(loc).cpu().numpy()
            frame = loc.cpu().numpy() @ ext.B
            depth.extend(-dist.min(1) * 1000)
            for D, X in zip(dist, frame):
                z = X[:, 2]
                frac = (z - ext.h[0]) / np.ptp(ext.h)
                xy = X[:, :2] - np.stack(
                    [np.interp(z, ext.h, ext.center[:, j]) for j in range(2)], 1
                )
                xy /= np.maximum(1e-8, np.linalg.norm(xy, axis=1)[:, None])
                dirs = []
                for ids in gr:
                    sel = ids[
                        (D[ids] > -0.0018)
                        & (D[ids] < 0.0031)
                        & (frac[ids] > 0.46)
                        & (frac[ids] < 0.79)
                    ]
                    dirs.append(np.median(xy[sel], axis=0) if len(sel) >= 3 else None)
                opposed.append(
                    dirs[0] is not None
                    and any(f is not None and f @ dirs[0] < -0.35 for f in dirs[1:])
                )
        return np.asarray(depth), np.asarray(opposed)

    aa = np.linspace(0, 1, 25)
    cost = []
    for a in aa:
        dep, opp = metrics(interp(a))
        cost.append(
            65 * np.maximum(dep - 1.8, 0) ** 2 + hold * ~opp * 90 + 0.90 * a * a
        )
    C = np.stack(cost, 1)
    best = None
    for stiffness in (220, 70, 500):
        back = np.zeros(C.shape, int)
        v = C[0]
        pen = stiffness * (aa[:, None] - aa[None, :]) ** 2
        for i in range(1, n):
            z = v[:, None] + pen
            back[i] = z.argmin(0)
            v = C[i] + z.min(0)
        path = np.empty(n, int)
        path[-1] = v.argmin()
        for i in range(n - 1, 0, -1):
            path[i - 1] = back[i, path[i]]
        for sigma in (1.5, 3.5, 6):
            l = interp(gaussian_filter1d(aa[path], sigma, mode="nearest"))
            sc, _ = measure(rig, l, t)
            bad = {i for i, g in enumerate(sc) if (g > rig.cap[i] + 0.045).any()}
            axes = evaluate(rig, l)
            bad.update(
                rig.idx(i) for i, x in axes.items() if x["max_excess_deg"] > 0.09
            )
            bad.add(rig.idx("R_Upperarm"))
            restore(rig, l, "R", bad)
            data = {**first, "local": l}
            ck = inspect(rig, run, k, data, ref, t, m)
            dp, op = metrics(l)
            score = (
                10000 * (not ck["limits_ok"])
                + 100 * max(dp.max() - 2.75, 0)
                + 1000 * max(0.98 - op[hold].mean(), 0)
                + dp.max() * 0.1
                + (1 - op[hold].mean()) * 3
            )
            if best is None or score < best[0]:
                best = score, data, ck
    _, d, ck = best
    # Only the deepest residual frames need a little more outward clearance.
    # Blend toward the exterior-safe branch in a smooth short window around each.
    for _ in range(3):
        cur = d["local"]
        dep, op = metrics(cur)
        bad = np.flatnonzero(dep > 2.65)
        if not len(bad):
            break
        opt = None
        path2 = coordinates(rig, cur, second, "R")
        for width in (3, 5, 8):
            w0 = np.maximum.reduce(
                [np.exp(-0.5 * ((np.arange(n) - i) / width) ** 2) for i in bad]
            )
            for amount in (0.15, 0.28, 0.45, 0.65):
                out = cur.copy()
                weight = amount * w0[:, None]
                for j, r, u, v, seq in path2:
                    out[:, j, :3, :3] = r @ (
                        Rotation.from_euler(seq, u + v * weight).as_matrix()
                        if seq
                        else exp(weight * v)
                    )
                sc, _ = measure(rig, out, t)
                ax = evaluate(rig, out)
                change = {i for i, g in enumerate(sc) if (g > rig.cap[i] + 0.04).any()}
                change.update(
                    rig.idx(i) for i, x in ax.items() if x["max_excess_deg"] > 0.09
                )
                change.add(rig.idx("R_Upperarm"))
                restore(rig, out, "R", change)
                dep1, op1 = metrics(out)
                data = {**first, "local": out}
                trial = inspect(rig, run, k, data, ref, t, m)
                if not trial["limits_ok"] or op1[hold].mean() < 0.975:
                    continue
                score = dep1.max() + 0.1 * (1 - op1[hold].mean())
                if opt is None or score < opt[0]:
                    opt = score, data, trial
        if opt is None or opt[0] >= dep.max():
            break
        _, d, ck = opt
    dst = root / "glass/final" / k
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "worker.npz", **d)
    ck.update(
        method="dynamic selection of exterior-safe palm configurations",
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((dst / "worker.npz").read_bytes()).hexdigest(),
    )
    write(dst / "check.json", ck)
    run_check(run, root / "glass", k)
    qa = read(dst / "verify.json")
    write(dst / "source.json", m)
    check(h, k, dst.parent)
    cc = read(dst / "skin-check.json")["after"]
    if cc["peak_inside_mm"] > 3 or cc["opposed_fraction"] < 0.97:
        qa["reasons"].append("exterior neck contact")
    if max(abs(humeral(rig, d["local"], s)).max() for s in "LR") > 90.02:
        qa["reasons"].append("humeral twist")
    write(dst / "verify.json", qa)
    if not qa["reasons"]:
        promote(dst, root / "final" / k)
    print(k, qa["reasons"], flush=True)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    pick(run, run / "a1-joint-replan", "pour_redwine_right_arm")
