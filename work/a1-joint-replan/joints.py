"""Audit the native Worker skeleton in its bind frames at the recorded timestamps."""

import json
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation


def read(p):
    return json.loads(p.read_text())


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def logrot(r):
    return (
        Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(*r.shape[:-2], 3)
    )


def exp(x):
    return (
        Rotation.from_rotvec(x.reshape(-1, 3)).as_matrix().reshape(*x.shape[:-1], 3, 3)
    )


def geo(r):
    return np.rad2deg(np.linalg.norm(logrot(r), axis=-1))


def limits(name):
    # Project acceptance envelope in the Worker bind frame. Return degrees
    # for static displacement, motion per 1/30 s and motion in half a second.
    j = name.removeprefix("L_").removeprefix("R_")
    if j in ("RL_BoneRoot", "Hip"):
        return 180, 3, 23
    if j in ("Head", "NeckTwist01", "NeckTwist02"):
        return (45 if j == "Head" else 40), 3, 28
    if j in ("Pelvis", "Waist", "Spine01", "Spine02"):
        return 38, 3, 25
    if j == "Clavicle":
        return 43, 4, 30
    if j == "Upperarm":
        return 155, 6, 58
    if j == "Forearm":
        return 165, 6, 62
    if j == "Hand":
        return 77, 4, 40
    if re.fullmatch(r"(Thumb|Index|Mid|Ring|Pinky)[123]", j):
        return (108 if j[-1] != "3" else 88), 6, 55
    if j == "Thigh":
        return 115, 5, 55
    if j == "Calf":
        return 150, 5, 55
    if j == "Foot":
        return 63, 4, 42
    if "Toe" in j:
        return 65, 4, 35
    if "Twist" in j or "ShareBone" in j:
        return 95, 6, 55
    return 60, 4, 40


class Rig:
    def __init__(self, run):
        src = np.load(run / "human41/output/worker-mocap-prior.npz")
        self.rest = src["rest"]
        self.parents = src["parents"]
        self.names = [s.split("/")[-1] for s in src["names"]]
        self.idx = self.names.index
        self.cap = np.array([limits(s) for s in self.names])

    def fk(self, local, world):
        g = np.empty_like(local)
        for j, p in enumerate(self.parents):
            g[:, j] = (world if p < 0 else g[:, p]) @ local[:, j]
        return g


def measure(rig, local, t):
    R = local[:, :, :3, :3].astype("f8")
    d = geo(rig.rest[None, :, :3, :3].swapaxes(-1, -2) @ R)
    rate = geo(R[:-1].swapaxes(-1, -2) @ R[1:]) / np.diff(t)[:, None] / 30
    ids = np.arange(len(t))
    end = np.searchsorted(t, t + 0.5 - 1e-7)
    ids = ids[end < len(t)]
    end = end[: len(ids)]
    span = (
        geo(R[ids].swapaxes(-1, -2) @ R[end]) * 0.5 / (t[end] - t[ids])[:, None]
        if len(ids)
        else np.zeros((1, len(rig.names)))
    )
    return np.column_stack([v.max(0) for v in (d, rate, span)]), np.column_stack(
        [v.argmax(0) for v in (d, rate, span)]
    )


def audit(run, out):
    import hashlib

    h = Rig(run)
    rows = {}
    for f in sorted((run / "a1-recorded-camera/tasks").glob("*/input.json")):
        m = read(f)
        key = m["key"]
        src = Path(m["worker"])
        data = np.load(src)
        t = np.load(f.parent / "extrinsics.npz")["timestamp_s"]
        assert hashlib.sha256(src.read_bytes()).hexdigest() == m["worker_sha256"]
        assert len(t) == len(data["local"]) == m["frames"] and np.all(np.diff(t) > 0)
        a, i = measure(h, data["local"], t)
        rows[key] = dict(
            frames=len(t),
            worker=str(src),
            sha256=m["worker_sha256"],
            scores=a.round(3).tolist(),
            worst_frames=i.tolist(),
        )
    write(out / "before.json", dict(joints=h.names, limits=h.cap.tolist(), tasks=rows))


if __name__ == "__main__":
    import sys

    audit(Path(sys.argv[1]), Path(sys.argv[2]))
