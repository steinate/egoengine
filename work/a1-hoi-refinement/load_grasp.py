"""Choose a three-patch food grasp using gravity and moment feasibility over the carry."""

import numpy as np
from scene_contacts import surface, unit, cone_residual


def choose(tri, mat, b, e, thumb):
    pts, ns = surface(tri, 45000)
    center = tri.reshape(-1, 3).mean(0)
    major = np.linalg.svd(pts - center, full_matrices=False)[2][0]
    up = unit(np.array([0.0, 0.0, 1.0]) @ mat[b, :3, :3])
    across = unit(np.cross(major, up))
    if (thumb - center) @ across < 0:
        across = -across
    up = unit(np.cross(across, major))
    if up @ (np.array([0, 0, 1.0]) @ mat[b, :3, :3]) < 0:
        up = -up
    norm = ns * np.where(np.sum(ns * (pts - center), axis=1) > 0, 1, -1)[:, None]
    best = None
    for ang in np.linspace(-0.48, 0.48, 7):
        side = across * np.cos(ang) + up * np.sin(ang)
        for below in (0.0, 0.23, 0.45):
            p = []
            n = []
            for s, along in [(1, 0), (-1, -0.009), (-1, 0.010)]:
                desired = unit(s * side - below * up)
                ideal = center + along * major + 0.013 * desired
                ix = np.argmin(
                    np.linalg.norm(pts - ideal, axis=1) + 0.009 * (1 - norm @ desired)
                )
                p.append(pts[ix])
                n.append(norm[ix])
            errs = [
                cone_residual(
                    p, n, np.array([0, 0, 1.0]) @ mat[t, :3, :3], np.zeros(3), center
                )
                for t in np.linspace(b, e - 1, 7, dtype=int)
            ]
            score = (
                max(errs) + 0.008 * abs(ang) - 0.008 * below + 0.006 * (1 + n[0] @ n[1])
            )
            if best is None or score < best[0]:
                best = (score, np.array(p), np.array(n))
    return best[1:]


def mechanism_patches(key, mode, tri, m, b, e, thumb, anchor):
    from scene_contacts import inputs, tp
    from track import loadcache
    import json

    src, _ = inputs(key)
    model = loadcache(json.load(open(src / "tracking.json"))["cache"])
    axis = unit(model["axis"])
    origin = model["origin"] * model["scale"]
    pts, ns = surface(tri, 60000)
    local = (anchor - m[:3, 3]) @ m[:3, :3]
    sample = pts - origin
    axial = sample @ axis
    rad = sample - axial[:, None] * axis
    radius = np.linalg.norm(rad, axis=1)
    if mode == "turn":
        near = np.linalg.norm(pts - local, axis=1) < 0.065
        if near.sum() < 100:
            near = np.ones(len(pts), bool)
        z0 = np.median(axial[near])
        r = np.quantile(radius[near], 0.82)
        center = origin + axis * z0
        u = thumb - center
        u = unit(u - axis * (u @ axis))
        v = unit(np.cross(axis, u))

        def point(angle):
            radial = u * np.cos(angle) + v * np.sin(angle)
            goal = center + r * radial
            score = np.linalg.norm(pts - goal, axis=1) + 0.018 * (
                1 - np.abs(ns @ radial)
            )
            idx = score.argmin()
            n = ns[idx] if ns[idx] @ radial > 0 else -ns[idx]
            return pts[idx], n

        return [
            np.stack(x)
            for x in zip(*[point(a) for a in (0, np.deg2rad(150), np.deg2rad(210))])
        ]
    # Capture a free edge with the thumb on the near face, the two fingers on the far face.
    limit = np.quantile(radius, 0.92)
    dist = np.linalg.norm(pts - local, axis=1)
    j = np.argmin(dist + 4 * np.maximum(0, limit - radius))
    p = pts[j]
    radial = unit(rad[j])
    norm = unit(np.cross(axis, radial))
    if (thumb - p) @ norm < 0:
        norm = -norm
    inward = p - 0.009 * radial
    result = []
    for sign, along in [(1, 0), (-1, -0.007), (-1, 0.008)]:
        w = sign * norm
        goal = inward + 0.008 * w + along * axis
        delta = pts - goal
        score = (
            np.linalg.norm(delta, axis=1)
            + 0.014 * (1 - abs(ns @ w))
            + 2 * np.maximum(0, -((pts - inward) @ w))
        )
        i = score.argmin()
        result.append((pts[i], ns[i] if ns[i] @ w > 0 else -ns[i]))
    return [np.stack(x) for x in zip(*result)]


def protruding_rail(tri, axis, up):
    """Find the raised handle relative to the fascia; the drawer rim is outside this height band."""
    points, normals = surface(tri, 80000)
    y = unit(np.cross(axis, up))
    height = points @ up
    lateral = points @ y
    depth = points @ axis
    mid = (height.min() + height.max()) * 0.5
    center = (lateral.min() + lateral.max()) * 0.5
    strip = (abs(height - mid) < 0.32 * np.ptp(height)) & (
        abs(lateral - center) < 0.33 * np.ptp(lateral)
    )
    fascia = np.quantile(depth[strip], 0.85)
    projected = strip & (depth > fascia + 0.003)
    if projected.sum() < 30:
        raise ValueError("No separate protruding handle")
    v = points[projected]
    n = normals[projected]
    z0 = np.median(v @ up)
    y0 = np.median(v @ y)
    front = np.quantile(v @ axis, 0.88)
    positions = []
    directions = []
    for sign, dy in ((1, 0), (-1, -0.006), (-1, 0.008)):
        desire = up * sign
        zgoal = z0 + sign * np.ptp(v @ up) * 0.40
        score = (
            abs(v @ y - y0 - dy)
            + abs(v @ up - zgoal)
            + 1.4 * abs(v @ axis - front)
            + 0.006 * (1 - abs(n @ desire))
        )
        i = np.argmin(score)
        positions.append(v[i])
        directions.append(n[i] if n[i] @ desire > 0 else -n[i])
    return np.array(positions), np.array(directions)
