"""Replan a full Worker episode against its registered end-effector paths."""

import argparse
import hashlib
from pathlib import Path
import warnings
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation
from contact import phases, skin_points
from joints import Rig, read, write, logrot, exp, geo, measure

D = np.pi / 180
FINGERS = ("Thumb", "Index", "Mid", "Ring", "Pinky")


def axis(i, a):
    v = np.zeros((*a.shape, 3))
    v[..., i] = a
    return exp(v)


def euler(r, seq):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            Rotation.from_matrix(r.reshape(-1, 3, 3))
            .as_euler(seq)
            .reshape(*r.shape[:-2], 3)
        )


def continuous_rotvec(r):
    x = logrot(r)
    for i in np.flatnonzero(np.linalg.norm(np.diff(x, axis=0), axis=1) > np.pi):
        j = i + 1
        if np.linalg.norm(x[j]) < 1.0e-8:
            continue
        alt = x[j] - 2 * np.pi * x[j] / np.linalg.norm(x[j])
        if np.linalg.norm(alt - x[i]) < np.linalg.norm(x[j] - x[i]):
            x[j] = alt
    return x


def limit_vector(x, maximum):
    return x * np.minimum(
        1, maximum / np.maximum(1.0e-9, np.linalg.norm(x, axis=-1, keepdims=True))
    )


def temporal(x, make, one, half):
    """Smooth only intervals violating an angular bound, on the rotation group."""
    x = x.copy()
    if len(x) < 2:
        return x
    for sigma in (1.1, 2, 3, 5, 8, 12, 18, 26, 39, 60, 85):
        R = make(x)
        err = np.zeros(len(x), bool)
        for lag, cap in ((1, one), (15, half)):
            if len(x) <= lag:
                continue
            bad = geo(R[:-lag].swapaxes(-1, -2) @ R[lag:]) > cap * 0.995
            if bad.any():
                jj = np.flatnonzero(bad)
                mask = np.zeros(len(x), bool)
                for offset in range(lag + 1):
                    mask[jj + offset] = True
                err |= mask
        if not err.any():
            break
        band = maximum_filter1d(
            err.astype(float), size=2 * int(2 * sigma) + 1, mode="nearest"
        )
        w = gaussian_filter1d(band, max(1, sigma * 0.6), mode="nearest")[:, None]
        x += (gaussian_filter1d(x, sigma, axis=0, mode="nearest") - x) * w
    return x


def finger(h, l, side):
    sign = 1 if side == "R" else -1
    for digit in FINGERS:
        for n in (1, 2, 3):
            j = h.idx(side + "_" + digit + str(n))
            r = h.rest[j, :3, :3]
            rel = r.T @ l[:, j, :3, :3]
            if n == 1 and digit == "Thumb":
                x = euler(rel, "XYZ")
                lo = np.array([-55, -69, -55]) * D
                hi = np.array([55, 69, 82]) * D
                x *= np.array([1, sign, sign])
                make = (
                    lambda a: axis(0, a[:, 0])
                    @ axis(1, sign * a[:, 1])
                    @ axis(2, sign * a[:, 2])
                )
            elif n == 1:
                x = euler(rel, "XYZ")[:, [0, 2]]
                x[:, 1] *= sign
                lo = np.array([-20, -4]) * D
                hi = np.array([20, 94]) * D
                make = lambda a: axis(0, a[:, 0]) @ axis(2, sign * a[:, 1])
            else:
                x = euler(rel, "ZYX")[:, :1] * sign
                lo = np.array([-3]) * D
                hi = np.array([100 if n == 2 else 82]) * D
                make = lambda a: axis(2, sign * a[:, 0])
            cap, step, half = h.cap[j]
            x = np.clip(x, lo, hi)
            x = temporal(x, make, step, half)
            v = logrot(make(x))
            l[:, j, :3, :3] = r @ exp(limit_vector(v, cap * D))


def arm(h, l, world, ref, side, iterations, run, m, swivel=False):
    js = [h.idx(side + "_" + s) for s in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    c, u, f, w = js
    rest = h.rest[js, :3, :3]
    source = l[:, js, :3, :3].copy()
    # Effective displacements of the five fingertips include each finger's new articulation.
    tip = [h.idx(side + "_" + s + "3") for s in FINGERS]
    after = h.fk(l, world)
    pads = skin_points(run, side, after)
    target = skin_points(run, side, ref)
    hold = phases(m, side, len(l))
    weights = np.where(hold, 2.8, 0.80)[:, :, None]
    loc = (pads - after[:, w, None, :3, 3]) @ after[:, w, :3, :3]
    gpar = after[:, h.parents[c]]
    pos = l[:, js][:, :, :3, 3].copy()
    # Solve clavicle, shoulder, elbow flexion + pronation, and wrist in their native bind frames.
    q = np.column_stack(
        [
            euler(rest[0].T @ source[:, 0], "XZY")[:, :2],
            continuous_rotvec(rest[1].T @ source[:, 1]),
            euler(rest[2].T @ source[:, 2], "XYZ")[:, :2],
            euler(rest[3].T @ source[:, 3], "YXZ"),
        ]
    )
    lo = D * np.array([-10, -24, -155, -155, -155, 3, -81, -45, -21, -41])
    hi = D * np.array([38, 24, 155, 155, 155, 143, 81, 45, 21, 41])

    def bound(x):
        x = np.clip(x, lo, hi)
        x[:, 2:5] = limit_vector(x[:, 2:5], 154.8 * D)
        x[:, :2] = limit_vector(x[:, :2], 42.9 * D)
        return x

    def rots(q):
        return (
            axis(0, q[:, 0]) @ axis(2, q[:, 1]),
            exp(q[:, 2:5]),
            axis(0, q[:, 5]) @ axis(1, q[:, 6]),
            axis(1, q[:, 7]) @ axis(0, q[:, 8]) @ axis(2, q[:, 9]),
        )

    def smooth(x):
        for ii, sl, fn in [
            (c, slice(0, 2), lambda x: axis(0, x[:, 0]) @ axis(2, x[:, 1])),
            (u, slice(2, 5), exp),
            (f, slice(5, 7), lambda x: axis(0, x[:, 0]) @ axis(1, x[:, 1])),
            (
                w,
                slice(7, 10),
                lambda x: axis(1, x[:, 0]) @ axis(0, x[:, 1]) @ axis(2, x[:, 2]),
            ),
        ]:
            x[:, sl] = temporal(x[:, sl], fn, *h.cap[ii, 1:])
        return bound(x)

    start = q.copy()
    # Move axial rotation from the wrist to the forearm before enforcing its range.
    redistribute = np.clip(q[:, 7] * 0.68, -1.25 - q[:, 6], 1.25 - q[:, 6])
    q[:, 6] += redistribute
    q[:, 7] -= redistribute
    if swivel:
        from swivel import choose

        q = choose(start, h, js, ref, rest, side)
    q = smooth(bound(q))
    prior = q.copy()

    def fk(x):
        rot = gpar[:, :3, :3]
        p = gpar[:, :3, 3]
        pts = []
        ori = []
        for j, M in enumerate(rots(x)):
            p = p + (rot @ pos[:, j, :, None])[..., 0]
            rot = rot @ rest[j] @ M
            pts.append(p)
            ori.append(rot)
        return pts, ori

    def evaluate(x):
        p, r = fk(x)
        P = loc @ r[3].swapaxes(-1, -2) + p[3][:, None]
        # Position targets in metres, with an orientation frame of 5 cm radius.
        return np.concatenate(
            [
                (P * weights).reshape(len(x), 15),
                p[3] * 1.25,
                p[2] * 0.23,
                p[1] * 0.2,
                (r[3] * 0.05).reshape(len(x), 9),
            ],
            axis=1,
        )

    goal = np.concatenate(
        [
            (target * weights).reshape(len(q), 15),
            ref[:, w, :3, 3] * 1.25,
            ref[:, f, :3, 3] * 0.23,
            ref[:, u, :3, 3] * 0.2,
            (ref[:, w, :3, :3] * 0.05).reshape(len(q), 9),
        ],
        axis=1,
    )
    I = np.eye(10)
    best = None
    for i in range(iterations + 1):
        pred = evaluate(q)
        err = goal - pred
        score = np.mean(err**2) + 0.22 * np.quantile(np.mean(err**2, axis=1), 0.98)
        if best is None or score < best[0]:
            best = (score, q.copy())
        if i == iterations or score < 1e-11:
            break
        # Central trajectories are solved together through the temporal projection.
        step = 0.0002
        J = np.stack(
            [(evaluate(q + I[k] * step) - pred) / step for k in range(10)], axis=2
        )
        jt = J.swapaxes(1, 2)
        proposal = np.linalg.solve(
            jt @ J + 0.0012 * I,
            (jt @ err[:, :, None]) + 0.00008 * (prior - q)[:, :, None],
        )[..., 0]
        q = smooth(
            bound(q + np.clip(proposal, -0.16, 0.16) * (0.8 if i < 12 else 0.45))
        )
    q = best[1]
    for j, R in enumerate(rots(q)):
        l[:, js[j], :3, :3] = rest[j] @ R
    # These helper bones drive the sleeve and forearm skin, not the hand endpoint.
    # Retain their calibrated starting twist and compensate for the new parent roll.
    change = q[:, 6] - start[:, 6]
    for name in ("ForearmTwist01", "ForearmTwist02"):
        j = h.idx(side + "_" + name)
        x = continuous_rotvec(
            h.rest[j, :3, :3].T @ l[:, j, :3, :3] @ axis(1, -0.33 * change)
        )
        l[:, j, :3, :3] = h.rest[j, :3, :3] @ exp(
            temporal(limit_vector(x, h.cap[j, 0] * D), exp, *h.cap[j, 1:])
        )
    return tip


def solve(h, run, out, key, iterations, swivel=False):
    m = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    src = Path(m["worker"])
    d = dict(np.load(src))
    old = d["local"]
    l = old.copy()
    world = d["world_transform"]
    t = np.load(run / "a1-recorded-camera/tasks" / key / "extrinsics.npz")[
        "timestamp_s"
    ]
    if not np.allclose(np.diff(t), 1 / 30, atol=0.0001):
        raise ValueError("unexpected episode frame interval")
    ref = h.fk(old, world)
    base, _ = measure(h, old, t)
    for j in range(len(h.names)):
        if (base[j] > h.cap[j] + 0.005).any():
            v = continuous_rotvec(h.rest[j, :3, :3].T @ l[:, j, :3, :3])
            v = temporal(limit_vector(v, h.cap[j, 0] * D), exp, *h.cap[j, 1:])
            l[:, j, :3, :3] = h.rest[j, :3, :3] @ exp(v)
    for side in "LR":
        # Start the IK from the actual source angles rather than an already clipped wrist.
        sl = [
            h.idx(side + "_" + s) for s in ("Clavicle", "Upperarm", "Forearm", "Hand")
        ]
        l[:, sl] = old[:, sl]
        finger(h, l, side)
        arm(h, l, world, ref, side, iterations, run, m, swivel)
        # Reuse exact rotations of a feasible source arm when all its controls
        # already satisfy the axis and temporal checks, including the helper bones.
        ids = [
            j
            for j, s in enumerate(h.names)
            if s.startswith(side + "_")
            and (
                "arm" in s
                or "Clavicle" in s
                or "Hand" in s
                or any(f in s for f in FINGERS)
            )
        ]
        if not np.any(base[ids] > h.cap[ids] + 0.005):
            delta = euler(h.rest[sl[-1], :3, :3].T @ old[:, sl[-1], :3, :3], "YXZ")
            if (
                np.all(abs(delta) < D * np.array([45, 21, 41]))
                and np.max(
                    geo(
                        old[:, ids][:, :, :3, :3].swapaxes(-1, -2)
                        @ l[:, ids][:, :, :3, :3]
                    )
                )
                < 1.0
            ):
                l[:, ids] = old[:, ids]
    plan = h.fk(l, world)
    stat, frames = measure(h, l, t)
    report = {}
    for s in "LR":
        ids = [h.idx(s + "_" + f + "3") for f in FINGERS]
        p = skin_points(run, s, plan)
        q = skin_points(run, s, ref)
        diff = np.linalg.norm(p - q, axis=2) * 1000
        mask = phases(m, s, len(t))
        held = diff[mask]
        report[s] = dict(
            p95_mm=float(np.percentile(diff, 95)),
            max_mm=float(diff.max()),
            worst_frame=int(np.unravel_index(diff.argmax(), diff.shape)[0]),
            contact_frames=int(mask.any(axis=1).sum()),
            hold_p95_mm=float(np.percentile(held, 95)) if len(held) else 0.0,
            hold_max_mm=float(held.max()) if len(held) else 0.0,
        )
    dest = out / "plans" / key
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "worker.npz", **{**d, "local": l})
    write(
        dest / "check.json",
        dict(
            key=key,
            frames=len(t),
            scores=stat.round(3).tolist(),
            worst_frames=frames.tolist(),
            landmarks=report,
            source_sha256=m["worker_sha256"],
            sha256=hashlib.sha256((dest / "worker.npz").read_bytes()).hexdigest(),
            limits_ok=bool((stat <= h.cap + 0.08).all()),
            eye_shift_mm=float(
                1000
                * np.max(
                    np.linalg.norm(
                        plan[:, [h.idx("L_Eye"), h.idx("R_Eye")]][:, :, :3, 3]
                        - ref[:, [h.idx("L_Eye"), h.idx("R_Eye")]][:, :, :3, 3],
                        axis=-1,
                    )
                )
            ),
        ),
    )
    print(key, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--swivel", action="store_true")
    p.add_argument("--iterations", type=int, default=24)
    a = p.parse_args()
    h = Rig(a.run)
    for k in a.keys:
        solve(h, a.run, a.out, k, a.iterations, a.swivel)
