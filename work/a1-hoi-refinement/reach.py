"""Contact-oriented two-bone initialization prior to joint collision optimization."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from scene_contacts import unit


def align(a, b, limit=np.pi):
    a, b = unit(a), unit(b)
    cross = np.cross(a, b)
    angle = np.arctan2(np.linalg.norm(cross, axis=-1), np.sum(a * b, axis=-1))
    return Rotation.from_rotvec(
        unit(cross) * np.minimum(limit, angle)[:, None]
    ).as_matrix()


def initialize(h, side, base, world, pads, goals, w, table):
    h.world = world
    fk = np.stack([h.fk(p) for p in base])
    upper, fore, wrist = [
        h.idx(side + "_" + j) for j in ("Upperarm", "Forearm", "Hand")
    ]
    shoulder, elbow, hand = [fk[:, j, :3, 3] for j in (upper, fore, wrist)]
    weighted = w.sum(1)
    gate = w.max(1)
    grasp = (w[:, 0] * w[:, 1]) > 0
    A = align(pads[:, 0] - pads[:, 1], goals[:, 0] - goals[:, 1], 0.95)
    rv = Rotation.from_matrix(A).as_rotvec() * grasp[:, None] * gate[:, None]
    swing = Rotation.from_rotvec(
        gaussian_filter1d(rv, 2, axis=0, mode="nearest")
    ).as_matrix()
    adjusted = (pads - hand[:, None]) @ swing.transpose(0, 2, 1) + hand[:, None]
    desired = hand + ((goals - adjusted) * w[:, :, None]).sum(1) / np.maximum(
        weighted[:, None], 1e-6
    )
    # Keep resting hands above and to the operator side of the table.
    # Start from that clear approach posture even for clips with an old hand below the top.
    rest = hand.copy()
    rest[:, 2] += np.maximum(0.0, table + 0.075 - pads[:, :, 2].min(1))
    rest[:, 1] -= 0.05
    desired = gate[:, None] * desired + (1 - gate[:, None]) * rest
    desired = gaussian_filter1d(desired, 1.35, axis=0, mode="nearest")
    L = np.linalg.norm(elbow - shoulder, axis=1)
    K = np.linalg.norm(hand - elbow, axis=1)
    u = unit(desired - shoulder)
    d = np.clip(
        np.linalg.norm(desired - shoulder, axis=1), abs(L - K) + 0.001, L + K - 0.0015
    )
    along = (L**2 - K**2 + d**2) / (2 * d)
    right = -world[:3, 0]
    forward = -world[:3, 1]
    sign = 1 if side == "R" else -1
    pole = sign * 0.75 * right - 0.32 * forward + np.array([0, 0, -0.32])
    pole = unit(pole - u * (u * pole).sum(1)[:, None])
    e = (
        shoulder
        + u * along[:, None]
        + pole * np.sqrt(np.maximum(0, L**2 - along**2))[:, None]
    )
    end = shoulder + u * d[:, None]
    du = align(elbow - shoulder, e - shoulder)

    # Preserve the native hinge plane by aligning both bone segments together.
    def frame(u, v):
        x = unit(u)
        z = unit(np.cross(x, v))
        return np.stack([x, np.cross(z, x), z], axis=-1)

    good = np.linalg.norm(np.cross(elbow - shoulder, hand - elbow), axis=1) > 0.0005
    du[good] = (
        frame(e - shoulder, end - e)
        @ frame(elbow - shoulder, hand - elbow).transpose(0, 2, 1)
    )[good]
    ur = du @ fk[:, upper, :3, :3]
    ef = (
        align((du @ (hand - elbow)[..., None]).squeeze(-1), end - e)
        @ du
        @ fk[:, fore, :3, :3]
    )
    wr = swing @ fk[:, wrist, :3, :3]
    out = base.copy()
    for j, par, rot in [
        (upper, fk[:, h.parents[upper], :3, :3], ur),
        (fore, ur, ef),
        (wrist, ef, wr),
    ]:
        out[:, j, :3, :3] = par.transpose(0, 2, 1) @ rot
    return out
