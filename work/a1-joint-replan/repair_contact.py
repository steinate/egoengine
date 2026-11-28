"""Test whether corrections away from a floating source grasp achieve opposed surface contact."""

from pathlib import Path
import sys
import numpy as np
import open3d as o3
from joints import Rig, read, write
from contact import skin_points
from verify import Geometry, windows


def evaluate(run, root, key, phase="precision"):
    h = Rig(run)
    m = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    dr = root / phase / "final" / key
    qa = read(dr / "verify.json")
    d = np.load(dr / "worker.npz")
    g = h.fk(d["local"], d["world_transform"])
    geom = Geometry(run, m)
    results = []
    for a, row in zip(windows(m), qa["contacts"]):
        if row["before_p95_mm"] < 20:
            continue
        side = a["side"][0].upper()
        s = side + "_"
        mesh = np.load(root / ("skin-" + side + ".npz"))
        dom = mesh["dom"]
        bones = ("Thumb", "Index", "Mid", "Ring", "Pinky")
        groups = [
            np.flatnonzero(np.isin(dom, [h.idx(s + b + str(i)) for i in range(1, 4)]))
            for b in bones
        ]
        idx = np.concatenate(groups)
        labs = np.repeat(np.arange(5), [len(z) for z in groups])
        xyz = skin_points(run, side, g, idx)
        scene, T = geom.get(a)
        b = row["begin"]
        e = row["end"]
        data = []
        for sub in np.array_split(np.arange(b, e), max(1, (e - b) // 12)):
            inv = T[sub]
            p = xyz[sub] @ inv[:, :3, :3].swapaxes(-1, -2) + inv[:, None, :3, 3]
            points = o3.core.Tensor(np.ascontiguousarray(p, "f"))
            closest = scene.compute_closest_points(points, nthreads=1)
            surf = closest["points"].numpy()
            nrm = closest["primitive_normals"].numpy()
            gap = np.linalg.norm(surf - p, axis=2)
            sd = scene.compute_signed_distance(points, nthreads=1, nsamples=3).numpy()
            for i in range(len(sub)):
                touched = (gap[i] <= 0.0035) & (sd[i] >= -0.002)
                thumb = (labs == 0) & touched
                others = (labs != 0) & touched
                dot = 1.0
                sep = 0.0
                if thumb.sum() >= 3 and others.sum() >= 3:
                    tn = nrm[i, thumb]
                    on = nrm[i, others]
                    vv = tn @ on.T
                    ti, oi = np.unravel_index(vv.argmin(), vv.shape)
                    dot = vv[ti, oi]
                    sep = np.linalg.norm(surf[i, thumb][ti] - surf[i, others][oi])
                data.append([dot < -0.4 and sep > 0.006, sd[i].min()])
        a = np.asarray(data)
        results.append(
            dict(
                object=row["object"],
                frames=e - b,
                opposed=int(a[:, 0].sum()),
                fraction=float(a[:, 0].mean()),
                max_penetration_mm=max(0.0, float(-a[:, 1].min() * 1000)),
                old_gap=row["before_p95_mm"],
                new_gap=row["after_p95_mm"],
            )
        )
    write(dr / "opposition.json", results)
    print(results)


if __name__ == "__main__":
    r = Path(sys.argv[1])
    evaluate(
        r,
        r / "a1-joint-replan",
        "sort_the_table_waste",
        sys.argv[2] if len(sys.argv) > 2 else "precision",
    )
