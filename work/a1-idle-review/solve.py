"""Fit a resting Worker arm in torso coordinates and check the native skinned hand in each ego camera."""

from pathlib import Path
import hashlib, json, os, shutil, sys
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

run = Path.cwd()
root = Path(os.environ.get("A1_IDLE_WORK", run / "a1-idle-review")).resolve()
reg = run / "a1-slim/published"
sys.path[:0] = [str(run / x) for x in ("a1-joint-replan/code", "a1-sort-posture")]
from fit import arm, params, mats, smooth
from joints import Rig, read, write, measure
from joint_axes import evaluate
from shoulder import humeral
from replan import euler, axis
from surface import make_model


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def spans(mask):
    e = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return e.reshape(-1, 2).tolist()


def cache():
    k = "sort_the_rubbish_1l1r"
    L, faces, sides, kinds, *_ = make_model(
        k, dict(np.load(reg / k / "worker.npz")), mesh_mode="source"
    )
    for si, s in enumerate("LR"):
        ix = np.unique(faces[(sides == si) & (kinds <= 1)])
        sparse.save_npz(root / (s + ".npz"), L[ix])


def interval(e):
    return (e.get("start", e.get("begin")), e.get("end_exclusive", e.get("end", -1) + 1))


def weights(n, windows, two, width):
    f = np.arange(n)
    if not windows:
        return np.zeros(n)
    if not two:
        return np.ones(n)
    w = np.zeros(n)
    for b, z in windows:
        w = np.maximum(
            w, smooth((f - b + 11 + width) / width) * smooth((z + 9 + width - f) / width)
        )
    # During short gaps the limb remains ready for the next grasp.
    for b, z in spans(w < 1):
        if b > 0 and z < n and z - b < width * 2:
            w[b:z] = 1
    return w


def park(h, l, g, s, lateral, forward, back):
    ids, fw = arm(h, l[:1], g[:1], s)
    shoulder = g[0, ids[1], :3, 3]
    a, b = np.linalg.norm(l[0, ids[2] : ids[2] + 1, :3, 3]), np.linalg.norm(l[0, ids[3], :3, 3])
    down = np.array([0, 0, -1.0])
    side = lateral * (1 if s == "R" else -1)
    elbow = shoulder + a * (down * 0.96 + side * 0.17 - forward * (0.12 + back * 0.46))
    wrist = shoulder + (a + b) * (
        down * (0.975 - 0.12 * back) + side * 0.16 - forward * (0.06 + back * 0.55)
    )

    def residual(v):
        q = np.zeros((1, 10))
        q[:, 2:6] = v
        p, R, ps = fw(q)
        bone = h.rest[ids[2], :3, 3]
        bone = bone / np.linalg.norm(bone)
        rot = Rotation.from_rotvec(v[:3]).as_quat()
        twist = 2 * np.arctan2(rot[:3] @ bone, rot[3])
        return np.r_[
            (ps[2][0] - elbow) * 8,
            (p[0] - wrist) * 10,
            (v[3] - 0.23) * 0.17,
            v[:3] * 0.014,
            np.maximum(abs(twist) - 1.48, 0) * 15,
            np.maximum(np.linalg.norm(v[:3]) - 2.63, 0) * 15,
        ]

    v = least_squares(
        residual, [0, 0, 0, 0.24], bounds=([-2.5] * 3 + [0.12], [2.5] * 3 + [0.55]), max_nfev=120
    ).x
    q = np.zeros(10)
    q[2:6] = v
    return q


def solve(k):
    cfg = read(reg / k / "config.json")
    seed_path = reg / k / "worker.npz"
    d = dict(np.load(seed_path))
    h = Rig(run)
    loc = d["local"]
    g = h.fk(loc, d["world_transform"])
    n = len(loc)
    base = loc.copy()
    lateral = g[0, h.idx("R_Upperarm"), :3, 3] - g[0, h.idx("L_Upperarm"), :3, 3]
    lateral[2] = 0
    lateral /= np.linalg.norm(lateral)
    forward = np.cross([0.0, 0, 1], lateral)
    windows = {
        s: [interval(e) for e in cfg["interaction_windows"] if e["side"][0].upper() == s]
        for s in "LR"
    }
    if k == "sort_the_rubbish_2l2r":
        windows["R"].append((386, 407))
    assert all(0 <= b < z <= n + 1 for es in windows.values() for b, z in es), (k, n, windows)
    two = all(windows.values())
    cameras = {
        v: dict(np.load(reg / k / "views" / v / "extrinsics.npz"))
        for v in cfg["views"]
        if v == "eyes" or (v == "tasks" and not cfg["views"][v]["input"].get("full_body"))
    }
    assert cameras, k
    reports = {}
    for s in "LR":
        sgn = 1 if s == "R" else -1
        ids, _ = arm(h, loc, g, s)
        q0 = params(h, base, ids)
        finger_ids = [
            h.idx(s + "_" + dgt + str(i))
            for dgt in ("Thumb", "Index", "Mid", "Ring", "Pinky")
            for i in (1, 2, 3)
        ]
        L = sparse.load_npz(root / (s + ".npz"))
        for width in (49, 72, 100, 140, 175, 215):
            w = weights(n, windows[s], two, width)
            loc[:, ids + finger_ids] = base[:, ids + finger_ids]
            if np.all(w == 1):
                reports[s] = dict(
                    contacts=windows[s], parked=[], transition=[], tested_frames=0, protected=n
                )
                break
            F = np.flatnonzero(w < 1)
            parked = np.flatnonzero(w == 0)
            for back in (0, 0.25, 0.5, 0.75, 1.0):
                qrest = park(h, base, g, s, lateral, forward, back)
                q = qrest + (q0 - qrest) * w[:, None]
                loc[:, ids] = base[:, ids]
                loc[F[:, None], ids, :3, :3] = h.rest[ids, :3, :3] @ mats(q[F])
                # Preserve native finger hinge axes through release. Preserve the complete original arm on protected frames.
                for j in finger_ids:
                    name = h.names[j]
                    seq = "XYZ" if name[-1] == "1" else "ZYX"
                    old = euler(h.rest[j, :3, :3].T @ base[:, j, :3, :3], seq)
                    target = np.zeros(3)
                    target[2 if seq == "XYZ" else 0] = sgn * np.deg2rad(
                        12 if "Thumb" in name else 18
                    )
                    a = target + (old - target) * w[:, None]
                    loc[F, j, :3, :3] = (
                        h.rest[j, :3, :3] @ Rotation.from_euler(seq, a[F]).as_matrix()
                    )
                gg = h.fk(loc, d["world_transform"])
                visible = {}
                for v, c in cameras.items():
                    bad = []
                    for i in parked:
                        G = gg[i, :, :3, :].transpose(0, 2, 1).reshape(-1, 3)
                        verts = L @ G
                        T = c["T_camera_cv_from_world"][i]
                        fx, fy, cx, cy = c["K_fx_fy_cx_cy"][i]
                        p = verts @ T[:3, :3].T + T[:3, 3]
                        x, y, z = p.T
                        # Convex separating plane certifies that all the triangles are outside.
                        planes = (
                            fx * x + cx * z,
                            (640 - cx) * z - fx * x,
                            fy * y + cy * z,
                            (360 - cy) * z - fy * y,
                            z - 0.015,
                        )
                        if min(t.max() for t in planes) >= 0:
                            bad.append(int(i))
                    visible[v] = len(bad)
                if not any(visible.values()):
                    break
            az = evaluate(h, loc)
            sc, _ = measure(h, loc, np.arange(n) / 30)
            exc = np.max(sc[ids + finger_ids] - h.cap[ids + finger_ids])
            if (
                exc <= 0.055
                and max(a["max_excess_deg"] for a in az.values()) <= 0.1
                and max(abs(humeral(h, loc, s))) <= 90.025
            ):
                break
        if s not in reports:
            reports[s] = dict(
                contacts=windows[s],
                parked=spans(w == 0),
                transition=spans((w > 0) & (w < 1)),
                protected=int(sum(w == 1)),
                tested_frames=len(parked),
                unconfirmed_visibility=visible,
                width=width,
                park_rad=qrest.tolist(),
                peak_limit_excess=round(float(exc), 4),
            )
            assert np.array_equal(
                loc[w == 1][:, ids + finger_ids], base[w == 1][:, ids + finger_ids]
            )
    dr = root / "final" / k
    dr.mkdir(parents=True, exist_ok=True)
    axes = evaluate(h, loc)
    sc, _ = measure(h, loc, np.arange(n) / 30)
    peaks = {s: float(np.abs(humeral(h, loc, s)).max()) for s in "LR"}
    ok = (
        max(sc.ravel() - h.cap.ravel()) <= 0.075
        and max(x["max_excess_deg"] for x in axes.values()) <= 0.1
        and max(peaks.values()) <= 90.025
        and not any(any(x.get("unconfirmed_visibility", {}).values()) for x in reports.values())
    )
    write(
        dr / "idle.json",
        dict(
            key=k,
            accepted=bool(ok),
            frames=n,
            sides=reports,
            limit_excess=float(np.max(sc - h.cap)),
            shoulder=peaks,
            axis_excess=max(x["max_excess_deg"] for x in axes.values()),
        ),
    )
    if not ok:
        print("REVIEW", k, read(dr / "idle.json"), flush=True)
        return
    p = dr / "worker.npz"
    if np.array_equal(loc, base):
        shutil.copyfile(seed_path, p)
    else:
        np.savez_compressed(p, **d)
    digest = sha(p)
    write(dr / "axes.json", dict(before=evaluate(h, base), after=axes, worker=digest))
    for v, view in cfg["views"].items():
        out = root / "review" / v / k
        out.mkdir(parents=True, exist_ok=True)
        m = dict(view["input"], worker=str(p), worker_sha256=digest, idle_release_renderer=True)
        write(out / "input.json", m)
        shutil.copyfile(reg / k / "views" / v / "extrinsics.npz", out / "extrinsics.npz")
    print("READY", k, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache()
    else:
        for k in sys.argv[1:]:
            solve(k)
