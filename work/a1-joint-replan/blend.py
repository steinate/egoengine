"""Select feasible intermediate limb solutions along the same bounded joint coordinates."""

from pathlib import Path
import sys, hashlib, traceback
import numpy as np
from scipy.spatial.transform import Rotation
from joints import Rig, read, write, exp, logrot, geo, measure
from replan import euler, axis, D
from contact import phases, skin_points
from refine import inspect
from verify import run_check
from remedy_batch import promote


def coordinates(h, aa, bb, side):
    trs = []
    for j, name in enumerate(h.names):
        if not name.startswith(side + "_"):
            continue
        typ = name.split("_", 1)[1]
        rest = h.rest[j, :3, :3]
        a, b = aa[:, j, :3, :3], bb[:, j, :3, :3]
        if np.max(abs(a - b)) < 1e-8:
            continue
        seq = (
            "XZY"
            if typ == "Clavicle"
            else (
                "XYZ"
                if typ in ("Forearm", "Thumb1")
                or typ.endswith("1")
                and typ.startswith(("Index", "Mid", "Ring", "Pinky"))
                else "YXZ" if typ == "Hand" else None
            )
        )
        if seq:
            v = euler(rest.T @ a, seq)
            db = (euler(rest.T @ b, seq) - v + np.pi) % (2 * np.pi) - np.pi
            trs.append((j, rest, v, db, seq))
        else:
            trs.append((j, a, None, logrot(a.swapaxes(1, 2) @ b), ""))
    return trs


def blend(run, root, key):
    m = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    h = Rig(run)
    src = dict(np.load(m["worker"]))
    world = src["world_transform"]
    ref = h.fk(src["local"], world)
    t = np.load(run / "a1-recorded-camera/tasks" / key / "extrinsics.npz")[
        "timestamp_s"
    ]
    dr = root / "final" / key
    prior = read(dr / "verify.json")
    if not prior["reasons"]:
        return
    choices = [
        p
        for p in [root / "remedy/final" / key, root / "surface/final" / key]
        if (p / "verify.json").exists()
    ]
    if not choices:
        return
    observed = np.load(dr / "worker.npz")["local"]
    out = observed.copy()
    for side in "LR":
        j = h.idx(side + "_Hand")
        mask = phases(m, side, len(t))
        goal = skin_points(run, side, ref)
        best = None
        for p in choices:
            trial = np.load(p / "worker.npz")["local"]
            trs = coordinates(h, observed, trial, side)
            for alpha in np.linspace(0, 1, 26):
                l = out.copy()
                for k, r, v, d, seq in trs:
                    l[:, k, :3, :3] = r @ (
                        Rotation.from_euler(seq, v + alpha * d).as_matrix()
                        if seq
                        else exp(alpha * d)
                    )
                g = h.fk(l, world)
                W = g[:, j, :3, :3]
                rr = [geo(W[lag:] @ W[:-lag].swapaxes(1, 2)).max() for lag in (1, 15)]
                err = (
                    np.linalg.norm(skin_points(run, side, g) - goal, axis=2)[mask]
                    * 1000
                )
                errs = np.array(
                    [np.percentile(err, 95), err.max()] if len(err) else [0, 0]
                )
                ratio = np.r_[errs / [9, 25], np.array(rr) / [7, 72]]
                utility = (
                    100 * max(0, max(ratio) - 1) + max(ratio) + 0.01 * np.mean(ratio)
                )
                if best is None or utility < best[0]:
                    sc, _ = measure(h, l, t)
                    if (sc <= h.cap + 0.085).all():
                        best = (utility, l)
        if best:
            out = best[1]
    dest = root / "blend/final" / key
    dest.mkdir(parents=True, exist_ok=True)
    src["local"] = out
    np.savez_compressed(dest / "worker.npz", **src)
    ck = inspect(h, run, key, src, ref, t, m)
    ck.update(
        method="bounded interpolation between alternative whole-arm configurations",
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((dest / "worker.npz").read_bytes()).hexdigest(),
    )
    write(dest / "check.json", ck)
    run_check(run, root / "blend", key)
    if not read(dest / "verify.json")["reasons"]:
        promote(dest, dr)
        print("ACCEPT", key, flush=True)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    root = run / "a1-joint-replan"
    keys = sys.argv[2:]
    for key in keys:
        try:
            blend(run, root, key)
        except Exception:
            traceback.print_exc()
