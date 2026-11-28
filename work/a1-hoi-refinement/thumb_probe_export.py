"""Export native geometry for a separate, unactuated-hinge counterfactual."""

import json
import numpy as np
from pathlib import Path
from thumb_lift import KEY, OLD, HERE, setup, Hand, Human
from continuous import inputs


def export():
    _, _, _, _, _, dom, lid = setup()
    new = HERE / (KEY + "-thumb-entry")
    lip = json.load(open(OLD / "motion.json"))["lip"]
    m = lid.mat[0]
    B = m[:3, :3] @ lid.basis
    origin = m[:3, :3] @ (lid.origin - lip["edge"] * lid.basis[:, 1]) + m[:3, 3]
    data = {
        "gravity": np.array([0, 0, -9.81]) @ B,
        "angle": np.load(inputs(KEY)[0] / "q-tracked.npy"),
    }
    # Sample each tile using the original triangles. Convexification is confined to a small region.
    uv = np.stack(
        np.meshgrid(np.linspace(-0.180, 0.163, 345), np.linspace(-0.009, 0.241, 251)),
        axis=-1,
    )

    def face(s):
        starts = np.concatenate([uv.copy(), np.full((*uv.shape[:2], 1), s * 0.1)], 2)
        starts[:, :, 1] -= lip["edge"]
        dr = np.zeros_like(starts)
        dr[:, :, 2] = -s
        hit = lid.ray.cast_rays(np.concatenate([starts, dr], 2).astype("f"))[
            "t_hit"
        ].numpy()
        return s * (0.1 - hit)

    lo = face(-1)
    hi = face(1)
    ok = np.isfinite(lo) & np.isfinite(hi) & (hi - lo > 0.0003)
    from scipy.spatial import ConvexHull

    n = 0
    for yy in range(0, len(uv) - 1, 30):
        for xx in range(0, len(uv[0]) - 1, 40):
            sl = np.s_[yy : yy + 31, xx : xx + 41]
            mask = ok[sl]
            if mask.sum() < 5:
                continue
            xy = uv[sl][mask]
            pts = np.r_[np.c_[xy, lo[sl][mask]], np.c_[xy, hi[sl][mask]]]
            hull = ConvexHull(pts)
            data["tile_" + str(n)] = pts[hull.vertices]
            n += 1
    for label, folder in [("previous", OLD), ("new", new)]:
        w = np.load(folder / "worker.npz")
        h = Hand(Human(), "R", w["local"], w["world_transform"], True)
        points = np.concatenate(
            [
                h.vertices(h.local[a : a + 20]).cpu().numpy()
                for a in range(0, len(w["time"]), 20)
            ]
        )
        points = (points - origin) @ B
        for j in [h.arm[-1], *h.digits]:
            name = h.h.short[j]
            vertices = points[:, dom == j]
            # Each convex phalanx follows the least-squares rigid motion of its full skin patch.
            centers = vertices.mean(1)
            centered = vertices - centers[:, None]
            basis = centered[229]
            u, _, vh = np.linalg.svd(basis.T @ centered)
            u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
            rotations = (u @ vh).transpose(0, 2, 1)
            hull = ConvexHull(basis)
            data[label + "_shape_" + name] = basis[hull.vertices]
            data[label + "_pos_" + name] = centers
            data[label + "_rot_" + name] = rotations
            data[label + "_p95fit_" + name] = np.quantile(
                np.linalg.norm(basis @ rotations.transpose(0, 2, 1) - centered, axis=2),
                0.95,
            )
    data["groups"] = np.array([h.h.short[j] for j in [h.arm[-1], *h.digits]])
    np.savez_compressed(new / "passive-probe.npz", **data)


if __name__ == "__main__":
    export()
