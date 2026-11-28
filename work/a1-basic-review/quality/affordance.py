"""Generate contact targets in metric object coordinates from surface geometry and task intent."""

import numpy as np
from scipy import ndimage


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def surface_samples(tri, count=120000):
    rng = np.random.default_rng(1623)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    idx = rng.choice(len(tri), count, p=area / area.sum())
    a, b = rng.random((2, count))
    a = np.sqrt(a)
    xyz = (
        (1 - a)[:, None] * tri[idx, 0]
        + (a * (1 - b))[:, None] * tri[idx, 1]
        + (a * b)[:, None] * tri[idx, 2]
    )
    return xyz, unit(cross[idx])


def handle_hole(x, up):
    """Find a side opening in the actual silhouette; the disk clearance is in metres."""
    forward = unit(np.cross(up, np.eye(3)[np.argmin(abs(up))]))
    other = np.cross(up, forward)
    height = x @ up
    best = None
    for angle in np.arange(0, np.pi, np.pi / 18):
        radial = np.cos(angle) * forward + np.sin(angle) * other
        uv = np.column_stack((x @ radial, height))
        low = uv.min(0) - 0.003
        pitch = max(0.001, np.ptp(uv, axis=0).max() / 180)
        cell = ((uv - low) / pitch).astype(int)
        mask = np.zeros(cell.max(0) + 4, bool)
        mask[tuple(cell.T)] = True
        solid = ndimage.binary_closing(mask, iterations=2)
        holes, count = ndimage.label(ndimage.binary_fill_holes(solid) & ~solid)
        for j in range(1, count + 1):
            dist = ndimage.distance_transform_edt(holes == j)
            ij = np.array(np.unravel_index(dist.argmax(), dist.shape))
            center = low + (ij + 0.5) * pitch
            clearance = dist[tuple(ij)] * pitch
            mid = np.median(uv[:, 0])
            if clearance < 0.008 or abs(center[0] - mid) < 0.20 * np.ptp(uv[:, 0]):
                continue
            if best is None or clearance > best[0]:
                sign = np.sign(center[0] - mid)
                best = clearance, radial * sign, center * np.array([sign, 1.0])
    return best


def choose_targets(tri, up, original_pads, intent, variation=0):
    x, normals = surface_samples(tri)
    up = unit(up)
    height = x @ up
    lo, hi = np.quantile(height, [0.005, 0.995])
    span = hi - lo
    if span < 0.025:
        raise ValueError("Object is too short for these grasp families")
    hole = handle_hole(x, up) if intent in ("carry_cup", "hang_cup") else None
    if hole is not None:
        clearance, radial, center = hole
        width = unit(np.cross(up, radial))
        r, z, depth = x @ radial, height, x @ width
        # Restrict to the protruding handle; exclude the cup neck and barrel.
        handle = r > center[0] + 0.001
        if not handle.any():
            raise ValueError("Empty outer handle sector")
        depth_center = np.median(depth[handle])
        # Approaching from either side gives mirror realizations on the same mesh.
        side = np.sign((original_pads[0] - original_pads[1]) @ width) or 1.0
        if variation % 2:
            side *= -1
        band = handle & (abs(z - center[1]) < 1.6 * clearance)
        if np.count_nonzero(band) < 20:
            raise ValueError("No supported side of handle")
        outer = np.quantile(r[band], 0.95)
        lateral = np.quantile(abs(depth[band] - depth_center), 0.88)
        targets = []
        for rr, zz, dd in [
            (outer, center[1] + 0.75 * clearance, side * lateral),
            (
                center[0] + clearance,
                center[1] + 0.40 * clearance,
                -side * lateral * 0.5,
            ),
            (
                center[0] + clearance,
                center[1] - 0.50 * clearance,
                -side * lateral * 0.5,
            ),
        ]:
            score = (r - rr) ** 2 + (z - zz) ** 2 + (depth - depth_center - dd) ** 2
            targets.append(x[np.argmin(np.where(band, score, np.inf))])
        # When hanging, keep the hole center available to the hook; collision and
        # release against the actual rack are checked in world space afterwards.
        return (
            np.asarray(targets),
            [0, 1, 2],
            dict(family="handle", opening_inradius_mm=1000 * clearance),
        )
    # Outer sidewall only. Estimate centre of the widest body slices, below the neck.
    band = (height > lo + 0.16 * span) & (height < lo + 0.65 * span)
    center = np.median(x[band], axis=0)
    radial = x - center
    radial -= np.outer(radial @ up, up)
    radii = np.linalg.norm(radial, axis=1)
    direction = unit(radial)
    facing = np.einsum("ij,ij->i", normals, direction)
    exterior = band & (abs(normals @ up) < 0.72) & (facing > 0.45)
    if exterior.sum() < 80:
        raise ValueError("Insufficient oriented sidewall")
    base = original_pads[0] - original_pads[1:].mean(0)
    base = unit(base - up * (base @ up))
    tangent = np.cross(up, base)
    # Vary approach azimuth, preserve thumb opposition and anatomical finger order.
    az = np.radians(
        np.array([0, 129, 161, 186, 205]) + [0, 30, -30, 60, -60][variation % 5]
    )
    targets = []
    dz = np.clip(span * 0.065, 0.009, 0.017)
    level = lo + 0.39 * span
    sign = np.sign((original_pads[1] - original_pads[4]) @ up) or 1
    for a, offset in zip(az, [0.3, 1.5, 0.5, -0.5, -1.5]):
        u = np.cos(a) * base + np.sin(a) * tangent
        z = level + sign * offset * dz
        region = exterior & (abs(height - z) < dz)
        if not region.any():
            raise ValueError("No sidewall at digit height")
        radius = np.quantile(radii[region], 0.82)
        wanted = center + up * (z - center @ up) + u * radius
        cost = np.linalg.norm(x - wanted, axis=1) + 0.007 * (1 - direction @ u)
        targets.append(x[np.argmin(np.where(region, cost, np.inf))])
    return (
        np.asarray(targets),
        list(range(5)),
        dict(family="body_wrap", height_fraction=0.39),
    )
