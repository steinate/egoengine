"""Offline bounded Worker IK for a rigid carry, using an object-frame grasp from the grasp bank."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def ease(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 - 15 * x + 6 * x * x)


def fk(local, parents, world):
    g = local.copy()
    for i, parent in enumerate(parents):
        g[:, i] = (world if parent < 0 else g[:, parent]) @ local[:, i]
    return g


def rot(axis, theta):
    return Rotation.from_rotvec(theta[:, None] * np.eye(3)[axis]).as_matrix()


def pose_arm(q, rest):
    return rest @ np.stack(
        [
            rot(0, q[:, 0]) @ rot(2, q[:, 1]),
            Rotation.from_rotvec(q[:, 2:5]).as_matrix(),
            rot(0, q[:, 5]),
            rot(1, q[:, 6]) @ rot(0, q[:, 7]) @ rot(2, q[:, 8]),
        ],
        axis=1,
    )


def solve(q, target, root, offsets, rest, low, high):
    """Contact pose residuals plus a temporal reference; batch all frames in a damped IK step."""

    def wrist(x):
        R = pose_arm(x, rest)
        w = root.copy()
        for j in range(4):
            w[:, :3, 3] += (w[:, :3, :3] @ offsets[:, j, :, None])[..., 0]
            w[:, :3, :3] = w[:, :3, :3] @ R[:, j]
        return w

    def residual(x):
        w = wrist(x)
        delta = Rotation.from_matrix(
            target[:, :3, :3].transpose(0, 2, 1) @ w[:, :3, :3]
        ).as_rotvec()
        return np.column_stack([w[:, :3, 3] - target[:, :3, 3], 0.065 * delta])

    for _ in range(45):
        y = residual(q)
        jac = np.stack(
            [(residual(q + d * 0.0001) - y) / 0.0001 for d in np.eye(9)], axis=-1
        )
        jt = jac.transpose(0, 2, 1)
        qref = gaussian_filter1d(q, 2.3, axis=0, mode="nearest")
        lam = 0.00017
        step = np.linalg.solve(
            jt @ jac + lam * np.eye(9),
            jt @ y[:, :, None] + lam * (q - qref)[:, :, None],
        )[..., 0]
        q = np.clip(q - np.clip(step, -0.15, 0.15), low, high)
        q[:, 2:5] /= np.maximum(
            1, np.linalg.norm(q[:, 2:5], axis=1, keepdims=True) / 2.7
        )
    return q


def stabilize(q, rotations):
    """Use a symmetric filter only around violations; do not delay the whole trajectory."""
    for _ in range(80):
        R = rotations(q)
        delta = R[:-1].transpose(0, 1, 3, 2) @ R[1:]
        speed = (
            Rotation.from_matrix(delta.reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(len(q) - 1, -1, 3)
        )
        vel = np.rad2deg(np.linalg.norm(speed, axis=-1)).max(1)
        acc = np.rad2deg(np.linalg.norm(np.diff(speed, axis=0), axis=-1)).max(1)
        idx = np.flatnonzero((np.r_[0.0, vel] > 11.8) | (np.r_[0.0, 0.0, acc] > 3.9))
        if not len(idx):
            break
        dist = np.abs(np.arange(len(q))[:, None] - idx).min(1)
        weight = np.exp(-0.5 * (dist / 4) ** 2)
        q = q + weight[:, None] * (
            gaussian_filter1d(q, 2.2, axis=0, mode="nearest") - q
        )
    return q


def export(z, rig, data, skin, joints, names, dest):
    g = fk(data["local"], rig["parents"], data["world_transform"])
    ids, weights = skin["ids"], skin["weight"]
    dom = ids[np.arange(len(ids)), weights.argmax(1)]
    result = {k: v for k, v in z.items() if not k.startswith(("after_", "before_"))}
    for j in joints:
        mask = dom == j
        pos = []
        offsets = skin["offset"][mask]
        for frame in np.array_split(g, 20):
            t = frame[:, ids[mask]]
            p = (t[..., :3, :3] @ offsets[..., None])[..., 0] + t[..., :3, 3]
            pos.append((p * weights[mask][None, :, :, None]).sum(2))
        v = np.concatenate(pos)
        center = v.mean(1)
        v -= center[:, None]
        base = v[(int(z["b"]) + int(z["e"])) // 2]
        u, _, vh = np.linalg.svd(base.T @ v)
        u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
        name = names[j]
        result["after_g_" + name] = base[ConvexHull(base).vertices]
        result["after_pos_" + name] = center
        result["after_rot_" + name] = (u @ vh).transpose(0, 2, 1)
    np.savez_compressed(dest, **result)


def fit(args):
    sys.path.insert(0, str(args.pads))
    from worker_pads import ARM_LOW, ARM_HIGH, FINGER_LOW, FINGER_HIGH, fingers

    z = dict(np.load(args.probe))
    rig = dict(np.load(args.rig))
    data = dict(np.load(args.worker))
    skin = dict(np.load(args.skin))
    names = [s.split("/")[-1] for s in rig["names"]]

    class Skeleton:
        idx = staticmethod(names.index)
        rest = rig["rest"]

    arm = [
        names.index(args.side + "_" + n)
        for n in ["Clavicle", "Upperarm", "Forearm", "Hand"]
    ]
    digits = [
        names.index(args.side + "_" + n + str(k))
        for n in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
        for k in (1, 2, 3)
    ]
    t = np.arange(len(data["local"]))
    T, b, e = z["T"], int(z["b"]), int(z["e"])
    if len(t) != len(T) or np.max(np.abs(np.diff(data["time"]) - 1 / 30)) > 1e-4:
        raise ValueError("expected paired 30 Hz source")
    pose = data["local"].copy()
    g = fk(pose, rig["parents"], data["world_transform"])
    old = g[:, arm[-1]]
    choice = next(v for v in json.loads(args.bank.read_text()) if v["i"] == args.grasp)
    target = T @ choice["H"]
    # Approach from outside the object, then close with both sides already at grasp height.
    follow = ease((t - b + 62) / 45) * ease((e + 36 - t) / 36)
    seated = ease((t - b + 25) / 20) * ease((e + 18 - t) / 18)
    w = old.copy()
    dr = Rotation.from_matrix(
        old[:, :3, :3].transpose(0, 2, 1) @ target[:, :3, :3]
    ).as_rotvec()
    w[:, :3, :3] = (
        old[:, :3, :3] @ Rotation.from_rotvec(follow[:, None] * dr).as_matrix()
    )
    outside = unit(target[:, :3, 3] - T[:, :3, 3])
    w[:, :3, 3] += follow[:, None] * (target[:, :3, 3] - old[:, :3, 3])
    w[:, :3, 3] += (follow * (1 - seated))[:, None] * args.standoff * outside
    # Compensate for the measured settling of an unactuated object during pre-grasp.
    # Fade this wrist-only offset out as soon as the recorded lift clears its support.
    lift = np.maximum(T[:, 2, 3] - T[b, 2, 3], 0)
    w[:, 2, 3] -= args.settling * follow * (1 - ease(lift / 0.04))
    rest = rig["rest"][arm, :3, :3]
    delta = rest.transpose(0, 2, 1) @ pose[:, arm, :3, :3]
    ang = lambda j, order: Rotation.from_matrix(delta[:, j]).as_euler(order)
    seed = np.column_stack(
        [
            ang(0, "XZY")[:, :2],
            Rotation.from_matrix(delta[:, 1]).as_rotvec(),
            ang(2, "XYZ")[:, 0],
            ang(3, "YXZ"),
        ]
    )
    q = solve(
        np.clip(seed, ARM_LOW, ARM_HIGH),
        w,
        g[:, rig["parents"][arm[0]]],
        pose[:, arm][:, :, :3, 3],
        rest,
        ARM_LOW,
        ARM_HIGH,
    )
    q = stabilize(q, lambda a: pose_arm(a, rest))
    pose[:, arm, :3, :3] = pose_arm(q, rest)
    # Blend in anatomical coordinates; retain coupling of middle and distal joints.
    sign = 1 if args.side == "R" else -1
    d = rig["rest"][digits, :3, :3].transpose(0, 2, 1) @ pose[:, digits, :3, :3]
    angles = lambda j, o: Rotation.from_matrix(d[:, j]).as_euler(o)
    f = [
        angles(0, "XYZ") * [1, sign, sign],
        sign * angles(1, "ZYX")[:, :1],
        sign * angles(2, "ZYX")[:, :1],
    ]
    for j in (3, 6, 9, 12):
        a = angles(j, "XYZ")
        f.extend((a[:, :1], sign * a[:, 2:3], sign * angles(j + 1, "ZYX")[:, :1]))
    original = gaussian_filter1d(np.column_stack(f), 1.4, axis=0, mode="nearest")
    closed = np.array(choice["q"])
    closed[[3, 4, 6, 7, 9, 10, 12, 13, 15, 16]] += args.squeeze
    opened = closed.copy()
    opened[[3, 4, 6, 7, 9, 10, 12, 13, 15, 16]] *= 0.40
    finger = np.clip(
        original * (1 - follow[:, None])
        + follow[:, None] * (opened + (closed - opened) * seated[:, None]),
        FINGER_LOW,
        FINGER_HIGH,
    )
    for i in t:
        pose[i] = fingers(Skeleton, args.side, finger[i], pose[i])
    data["local"] = pose
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "worker.npz", **data)
    export(z, rig, data, skin, [arm[-1], *digits], names, args.out / "probe.npz")
    measured = fk(pose, rig["parents"], data["world_transform"])[:, arm[-1], :3, 3]
    motion = (
        Rotation.from_matrix(
            (
                pose[:-1, arm + digits, :3, :3].transpose(0, 1, 3, 2)
                @ pose[1:, arm + digits, :3, :3]
            ).reshape(-1, 3, 3)
        )
        .as_rotvec()
        .reshape(len(t) - 1, -1, 3)
    )
    stats = dict(
        grasp=args.grasp,
        prior=choice["prior"],
        carry_peak_wrist_mm=float(
            np.linalg.norm(measured[b:e] - w[b:e, :3, 3], axis=1).max() * 1000
        ),
        max_step_deg=float(np.rad2deg(np.linalg.norm(motion, axis=2).max())),
        max_delta_step_deg=float(
            np.rad2deg(np.linalg.norm(np.diff(motion, axis=0), axis=2).max())
        ),
    )
    (args.out / "fit.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("worker", "rig", "skin", "probe", "bank", "out", "pads"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--side", choices=["L", "R"], required=True)
    p.add_argument("--grasp", type=int, required=True)
    p.add_argument("--squeeze", type=float, default=0.0)
    p.add_argument("--settling", type=float, default=0.0)
    p.add_argument("--standoff", type=float, default=0.035)
    fit(p.parse_args())
