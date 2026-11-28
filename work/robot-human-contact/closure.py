"""Geometry-selected closure timing; common candidates, no task-specific poses."""

import numpy as np
from scipy.spatial.transform import Rotation
from geometry import fk, hits


def plan(rig, skin, side, grip):
    names = [s.split("/")[-1] for s in rig["names"]]
    ids = [
        names.index(side + "_" + d + str(j))
        for d in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
        for j in [1, 2, 3]
    ]
    rest = rig["rest"]
    A = rest[ids, :3, :3]
    vectors = Rotation.from_matrix(A.transpose(0, 2, 1) @ grip).as_rotvec()
    steps = np.linspace(0, 1, 25)
    best = None
    records = []
    for delay in [0.0, 0.15, 0.3, 0.45]:
        for thumb_first in ([False] if delay == 0 else [False, True]):
            early = np.clip(steps / (1 - delay), 0, 1)
            late = np.clip((steps - delay) / (1 - delay), 0, 1)
            thumb, finger = (early, late) if thumb_first else (late, early)
            phase = np.concatenate(
                [
                    np.repeat(thumb[:, None], 3, axis=1),
                    np.repeat(finger[:, None], 12, axis=1),
                ],
                axis=1,
            )
            # Zero endpoint velocities; all four non-thumb fingers share time.
            phase = phase**3 * (10 - 15 * phase + 6 * phase**2)
            curve = A[None] @ Rotation.from_rotvec(
                (phase[:, :, None] * vectors[None]).reshape(-1, 3)
            ).as_matrix().reshape(len(steps), 15, 3, 3)
            poses = np.repeat(rest[None], len(steps), 0)
            poses[:, ids, :3, :3] = curve
            G = fk(poses, rig["parents"], np.eye(4))
            bad = []
            for i in range(len(steps)):
                v = skin.points(G[i])
                count = sum(
                    hits(v[a], v[b])
                    for j, a in enumerate(skin.faces)
                    for b in skin.faces[j + 1 :]
                )
                if count:
                    bad.append(dict(sample=i, intersections=count))
            score = (len(bad), sum(x["intersections"] for x in bad), delay)
            record = dict(delay=delay, thumb_first=thumb_first, crossing_samples=bad)
            records.append(record)
            if best is None or score < best[0]:
                best = (score, curve, record)
            if not bad:
                return curve, dict(
                    selected=record,
                    candidates=records,
                    passed_sampled_self_collision=True,
                )
    return best[1], dict(
        selected=best[2], candidates=records, passed_sampled_self_collision=False
    )


def sample(curve, t):
    x = np.clip(t, 0, 1) * (len(curve) - 1)
    lo = int(x)
    hi = min(lo + 1, len(curve) - 1)
    a = x - lo
    R = Rotation.from_matrix(curve[lo].transpose(0, 2, 1) @ curve[hi]).as_rotvec()
    return curve[lo] @ Rotation.from_rotvec(R * a).as_matrix()
