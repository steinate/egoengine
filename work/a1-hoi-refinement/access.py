"""Rank affordances over the whole motion, with clearance for an approaching palm."""

import numpy as np
from scipy.ndimage import map_coordinates
from scene_contacts import surface, tp, unit


def clearance(points, grid):
    field, lo, hi = grid
    uv = np.clip((points - lo) / (hi - lo), 0.0, 1.0) * (
        np.asarray(field.shape[::-1]) - 1
    )
    return map_coordinates(
        field, uv[..., ::-1].T, order=1, mode="nearest", prefilter=False
    ) + np.linalg.norm(
        np.maximum(0.0, lo - points) + np.maximum(0.0, points - hi), axis=-1
    )


def accessible(c, b, e, part, mode, parts, grids, table):
    tri, mat = parts[part]
    pts, _ = surface(tri, 16000)
    ref = (b + e - 1) // 2
    origin = tp(np.linalg.inv(mat[ref]), c["anchor"][ref])
    dist = np.linalg.norm(pts - origin, axis=-1)
    # The handle or free edge may be offset from the robot TCP when a large gripper closes.
    keep = np.argsort(dist)[: min(len(pts), max(400, (dist < 0.15).sum())) : 3]
    pts = pts[keep]
    score = dist[keep].copy()
    for t in np.linspace(b, e - 1, 5, dtype=int):
        world = tp(mat[t], pts)
        for delta, margin in [
            (np.zeros(3), 0.004),
            (np.array([0, -0.027, 0.012]), 0.013),
            (np.array([0, -0.058, 0.024]), 0.022),
        ]:
            p = world + delta
            for other, (_, m) in parts.items():
                if other == part and delta[1] == 0:
                    continue
                local = (p - m[t, :3, 3]) @ m[t, :3, :3]
                score += 1.5 * np.maximum(0.0, margin - clearance(local, grids[other]))
            score += np.maximum(0.0, table + 0.003 - p[:, 2])
    best = pts[score.argmin()]
    return mat[:, :3, :3] @ best + mat[:, :3, 3]
