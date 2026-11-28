"""Select one measured, opposed hand posture and transport it with the rigid object."""

import numpy as np
from scipy.spatial.transform import Rotation
import open3d as o3
from joints import read, geo, exp, logrot
from verify import Geometry, windows
from contact import skin_points


def transport(run, root, m, h, l, world, target):
    key = m["key"]
    geom = Geometry(run, m)
    g = h.fk(l, world)
    arm = "R"
    skin = np.load(root / "skin-R.npz")
    digits = ("Thumb", "Index", "Mid", "Ring", "Pinky")
    groups = [
        np.flatnonzero(
            np.isin(skin["dom"], [h.idx("R_" + d + str(i)) for i in (1, 2, 3)])
        )
        for d in digits
    ]
    inds = np.concatenate(groups)
    ids0 = np.repeat(np.arange(5), list(map(len, groups)))
    xyz = skin_points(run, "R", g, inds)
    bone = [h.idx("R_" + digit + str(i)) for digit in digits for i in range(1, 4)]
    trace = []
    for ev in windows(m):
        if ev.get("object") not in ("b1", "b11"):
            continue
        scene, T = geom.get(ev)
        first = ev["begin"]
        last = ev["end"]
        frames = np.arange(first, last)
        Ti = np.linalg.inv(T)
        candidates = []
        for f in frames:
            p = xyz[f] @ T[f, :3, :3].T + T[f, :3, 3]
            query = o3.core.Tensor(np.ascontiguousarray(p, "f"))
            near = scene.compute_closest_points(query, nthreads=1)
            pt = near["points"].numpy()
            nr = near["primitive_normals"].numpy()
            gap = np.linalg.norm(p - pt, axis=1)
            sd = scene.compute_signed_distance(query, nthreads=1, nsamples=3).numpy()
            touch = (gap < 0.0035) & (sd > -0.002)
            a = touch & (ids0 == 0)
            b = touch & (ids0 != 0)
            if a.sum() < 3 or b.sum() < 3:
                continue
            mat = nr[a] @ nr[b].T
            if (mat < -0.42).any(0).sum() < 3 or (mat < -0.42).any(1).sum() < 3:
                continue
            rel = T[f] @ target[f]
            carried = Ti[frames] @ rel
            distance = np.linalg.norm(carried[:, :3, 3] - target[frames, :3, 3], axis=1)
            angle = geo(carried[:, :3, :3].swapaxes(1, 2) @ target[frames, :3, :3])
            cost = (
                2 * np.quantile(distance, 0.95)
                + np.quantile(angle, 0.95) * 0.001
                + max(0, -sd.min()) * 60
            )
            candidates.append((cost, f))
        if not candidates:
            raise ValueError("No clear opposed grip for " + ev["object"])
        score, j = min(candidates)
        trace.append((ev["object"], int(j), float(score)))
        span = np.arange(max(0, first - 24), min(len(l), last + 24))
        w = np.clip(np.minimum((span - first + 24) / 24, (last + 24 - span) / 24), 0, 1)
        w = w * w * (3 - 2 * w)
        carried = Ti[span] @ (T[j] @ target[j])
        cur = target[span].copy()
        target[span, :3, 3] = (
            cur[:, :3, 3] + (carried[:, :3, 3] - cur[:, :3, 3]) * w[:, None]
        )
        target[span, :3, :3] = cur[:, :3, :3] @ exp(
            logrot(cur[:, :3, :3].swapaxes(1, 2) @ carried[:, :3, :3]) * w[:, None]
        )
        for b in bone:
            R = l[span, b, :3, :3].copy()
            l[span, b, :3, :3] = R @ exp(
                logrot(R.swapaxes(1, 2) @ l[j, b, :3, :3]) * w[:, None]
            )
    return trace
