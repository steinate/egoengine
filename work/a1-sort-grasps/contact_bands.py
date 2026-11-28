"""Choose accessible antipodal patches on the barrel, accounting for dents in the scanned bottle."""

import numpy as np
from scipy.ndimage import map_coordinates


def align(surf, sites, axis):
    p = np.unique(surf.vertices.round(5), axis=0)
    coords = ((p - surf.origin) / surf.step).T
    n = np.stack(
        [
            map_coordinates(t, coords, order=1, prefilter=False)
            for t in np.gradient(surf.field, surf.step)
        ],
        1,
    )
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-7)
    # Broad, exterior sidewalls. Reject axial end caps and inward-facing creases.
    c = (p.min(0) + p.max(0)) / 2
    rad = p - c
    rad -= (rad @ axis)[:, None] * axis
    score = (rad * n).sum(1) / np.maximum(np.linalg.norm(rad, axis=1), 1e-8)
    ok = (score > 0.62) & (abs(n @ axis) < 0.70)
    p = p[ok]
    n = n[ok]
    candidates = np.argsort(np.linalg.norm(p - sites[0], axis=1))[:360:3]
    best = None
    for i in candidates:
        ray = p[i] - p
        span = np.linalg.norm(ray, axis=1)
        ray /= np.maximum(span[:, None], 1e-6)
        allowed = (
            ((n @ n[i]) < -0.58)
            & ((ray @ n[i]) > 0.52)
            & ((ray * n).sum(1) < -0.50)
            & (span > 0.027)
        )
        if not allowed.any():
            continue
        pool = p[allowed]
        cost = ((pool[:, None] - sites[None, 1:]) ** 2).sum(-1)
        ids = cost.argmin(0)
        val = (
            0.75 * np.linalg.norm(p[i] - sites[0]) ** 2 + cost[ids, np.arange(4)].mean()
        )
        if best is None or val < best[0]:
            best = (val, np.vstack([p[i], pool[ids]]))
    if best is None:
        raise ValueError("No accessible pair of opposing bottle surfaces")
    return best[1]
