"""Follow the recorded handle grasp with a lowered, ipsilateral elbow on the Worker rig."""

from probe import k, run, load
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy import sparse
from scipy.sparse.linalg import spsolve
from contact import skin_points
from scipy.spatial.transform import Rotation
from joints import read, logrot, exp, measure
from replan import euler, axis, D
from digits import Finger

root = run / "a1-microwave"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def solve(output=None):
    cfg = read(Path(__file__).with_name(k + ".json"))
    if sha(run / cfg["seed"]) != cfg["seed_sha256"]:
        raise ValueError("Wrong Worker seed for this task")
    h, d, a = load()
    clip = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    base = dict(np.load(clip["worker"]))
    cam = a["T_world_from_camera_cv"][:, :3, 3]
    target = h.fk(base["local"], base["world_transform"])
    pose = d["local"]
    g = h.fk(pose, d["world_transform"])
    js = [h.idx("R_" + n) for n in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    parent = g[:, h.parents[js[0]]]
    link = pose[:, js][:, :, :3, 3].astype("d")
    rest = h.rest[js, :3, :3]
    rr = rest.transpose(0, 2, 1) @ pose[:, js, :3, :3]
    old = np.c_[
        euler(rr[:, 0], "XZY")[:, :2],
        logrot(rr[:, 1]),
        euler(rr[:, 2], "XYZ")[:, :2],
        euler(rr[:, 3], "YXZ"),
    ]
    n = len(g)
    q = np.repeat(old[0:1], n, axis=0)
    bone = h.rest[js[2], :3, 3].copy()
    bone /= np.linalg.norm(bone)
    src = g[:, js[-1]]
    index = np.arange(n)
    held = np.logical_or.reduce(
        [
            (index >= begin) & (index < end)
            for begin, end in cfg["contact_frames_half_open"]
        ]
    )
    mix = gaussian_filter1d(held.astype(float), 4)[:, None, None]
    before_skin = skin_points(run, "R", target)[:, :3]
    current_skin = skin_points(run, "R", g)[:, :3]
    goal = current_skin * (1 - mix) + before_skin * mix
    refq = q.copy()
    with np.load(run / "a1-joint-replan/skin-R.npz") as mesh:
        fingers = [
            Finger(h, pose, mesh, i, name) for i, name in enumerate(cfg["digits"])
        ]
    finger_prior = np.column_stack([f.q for f in fingers])
    q = np.column_stack([q] + [f.q for f in fingers])
    dimension = q.shape[1]
    eye = np.eye(dimension)
    ranges = np.cumsum([10] + [f.q.shape[1] for f in fingers])
    I = sparse.eye(n, format="csr")
    diff = I[1:] - I[:-1]
    second = diff[1:] - diff[:-1]
    temporal = sparse.kron(
        cfg["velocity_weight"] * (diff.T @ diff)
        + cfg["acceleration_weight"] * (second.T @ second),
        sparse.eye(dimension),
        format="csr",
    )
    lo = np.array(cfg["arm_min_deg"]) * D
    hi = np.array(cfg["arm_max_deg"]) * D
    lo = np.concatenate([lo] + [f.lo for f in fingers])
    hi = np.concatenate([hi] + [f.hi for f in fingers])
    neutral = src[0, :3, :3]

    def fk(q):
        m = np.stack(
            [
                axis(0, q[:, 0]) @ axis(2, q[:, 1]),
                exp(q[:, 2:5]),
                axis(0, q[:, 5]) @ axis(1, q[:, 6]),
                axis(1, q[:, 7]) @ axis(0, q[:, 8]) @ axis(2, q[:, 9]),
            ],
            1,
        )
        r = parent[:, :3, :3]
        p = parent[:, :3, 3]
        points = []
        for j in range(4):
            p = p + (r @ link[:, j, :, None])[:, :, 0]
            r = r @ rest[j] @ m[:, j]
            points.append(p)
        return m, points, r

    def err(q):
        m, (_, s, e, w), r = fk(q)
        ec = e - cam
        # Keep the sleeve outboard of the eye, and the forearm below the line of sight.
        sh = Rotation.from_matrix(m[:, 1]).as_quat()
        tw = abs(
            (2 * np.arctan2(sh[:, :3] @ bone, sh[:, 3]) + np.pi) % (2 * np.pi) - np.pi
        )
        pads = np.stack(
            [f.fk(q[:, a:b])[0] for f, a, b in zip(fingers, ranges[:-1], ranges[1:])],
            axis=1,
        )
        hand = w[:, None] + pads @ r.transpose(0, 2, 1)
        return np.c_[
            ((hand - goal) * 8.0).reshape(n, 9),
            (r - neutral).reshape(n, 9) * 0.057,
            (q[:, :10] - refq) * 0.024,
            (q[:, 10:] - finger_prior) * 0.017,
            np.minimum(ec[:, 0] - cfg["right_elbow_minimum_lateral_offset_m"], 0) * 3,
            np.maximum(ec[:, 2] + cfg["right_elbow_minimum_drop_from_camera_m"], 0) * 3,
            (e[:, 2] - s[:, 2] + 0.14) * 0.30,
            (ec[:, 0] - 0.27) * 0.20,
            (e[:, 1] - s[:, 1] - 0.015) * 0.14,
            np.maximum(tw - cfg["humerus_twist_soft_limit_deg"] * D, 0) * 0.75,
            np.maximum(np.linalg.norm(q[:, 2:5], axis=1) - 145 * D, 0) * 0.8,
            np.maximum(np.linalg.norm(q[:, :2], axis=1) - 42.5 * D, 0),
            q[:, 6:10] * 0.006,
        ]

    for it in range(cfg["iterations"]):
        v = err(q)
        J = np.stack([(err(q + di * 0.00004) - v) / 0.00004 for di in eye], 2)
        jt = J.transpose(0, 2, 1)
        grad = (jt @ v[:, :, None])[:, :, 0] + (temporal @ q.ravel()).reshape(
            n, dimension
        )
        blocks = jt @ J + eye * 0.001
        A = (
            sparse.bsr_matrix(
                (blocks, np.arange(n), np.arange(n + 1)),
                shape=(n * dimension, n * dimension),
            ).tocsr()
            + temporal
        )
        block = ((q < lo + 0.00003) & (grad > 0)) | ((q > hi - 0.00003) & (grad < 0))
        mask = sparse.diags((~block).ravel().astype(float))
        mat = (mask @ A @ mask + sparse.diags(block.ravel().astype(float))).tocsc()
        dq = spsolve(mat, (-grad * ~block).ravel()).reshape(n, dimension)
        q = (q + 0.8 * dq / np.maximum(1, abs(dq).max(1) / 0.14)[:, None]).clip(lo, hi)
    q = gaussian_filter1d(q, 1.35, axis=0, mode="nearest")
    m, (_, s, e, w), r = fk(q)
    pose[:, js, :3, :3] = rest @ m
    for f, a1, b1 in zip(fingers, ranges[:-1], ranges[1:]):
        pose[:, f.js, :3, :3] = f.rest @ f.fk(q[:, a1:b1])[1]
    out = Path(output) if output else root / "final" / k
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "worker.npz", **d)
    sc, _ = measure(h, pose, a["timestamp_s"])
    native = skin_points(run, "R", h.fk(pose, d["world_transform"]))[:, :3]
    drift = np.linalg.norm(native[held] - before_skin[held], axis=2) * 1000
    print(
        "Right elbow relative to camera (m)",
        (e - cam).min(0),
        (e - cam).max(0),
        "held fingertip drift P95 and peak (mm)",
        np.percentile(drift, [95, 100]),
        "arm angle and motion measurements",
        [(h.names[j], sc[j].round(2)) for j in js],
        flush=True,
    )


if __name__ == "__main__":
    solve(sys.argv[1] if len(sys.argv) > 1 else None)
