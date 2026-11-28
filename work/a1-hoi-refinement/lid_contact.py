"""Measure and correct interference against the two faces of a native folding panel."""

import json, sys
import numpy as np
import open3d as o3
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from surface_fit import *
from surface_audit import evaluate
from surface_wrist import translate_wrist


def distance(points, tri):
    ray = o3.t.geometry.RaycastingScene(nthreads=2)
    ray.add_triangles(
        tri.reshape(-1, 3).astype("f"),
        np.arange(tri.size // 3, dtype="uint32").reshape(-1, 3),
    )
    shape = points.shape[:2]
    lo = tri.min((0, 1))
    hi = tri.max((0, 1))
    relevant = ((points >= lo - [0, 0, 0.055]) & (points <= hi + [0, 0, 0.07])).all(2)
    v = points[relevant]
    deep = np.zeros(shape, np.float32)
    lower = np.zeros(shape, np.float32)
    if len(v):
        start = v.copy()
        start[:, 2] = hi[2] + 0.1
        dirs = np.tile([0, 0, -1], (len(v), 1))
        top = (
            start[:, 2] - ray.cast_rays(np.c_[start, dirs].astype("f"))["t_hit"].numpy()
        )
        start[:, 2] = lo[2] - 0.1
        bottom = (
            start[:, 2]
            + ray.cast_rays(np.c_[start, -dirs].astype("f"))["t_hit"].numpy()
        )
        depth = top - v[:, 2]
        both = np.isfinite(top) & np.isfinite(bottom)
        deep[relevant] = np.where(both, np.maximum(0, depth), 0)
        lower[relevant] = np.where(
            both, np.maximum(0, np.minimum(depth, v[:, 2] - bottom)), 0
        )
    return deep.max(1), lower.max(1)


def run(key, start, version="surface-top"):
    parts, table, _ = geometry(key)
    old = old_dir(key)
    src = HERE / (key + "-" + start)
    out = HERE / (key + "-" + version)
    out.mkdir(exist_ok=True)
    info = json.load(open(src / "retarget.json"))
    w = dict(np.load(src / "worker.npz"))
    report = {}
    result = {}
    for variant in ["before", "candidate", "after"]:
        ROW = []
        for c in info["contacts"]:
            tri, M = parts[c["link"]]
            b, e = c["start"], c["end_exclusive"]
            side = c["side"][0].upper()
            human = Human()
            skin, _, _ = surface_skin(human, side, True)
            local = (
                np.load(old / "worker.npz")["local"]
                if variant == "before"
                else w["local"]
            )
            h = Hand(human, side, local, w["world_transform"], skin=skin)
            P = np.concatenate(
                [
                    h.vertices(h.local[a : a + 15]).cpu().numpy()
                    for a in range(0, len(local), 15)
                ]
            )
            lp = (P - M[:, None, :3, 3]) @ M[:, :3, :3]
            top, depth = distance(lp, tri)
            ROW.append(
                dict(
                    side=side,
                    peak_inside_slab_mm=round(float(depth.max() * 1000), 3),
                    loaded_wrong_side_mm=round(float(top[b:e].max() * 1000), 3),
                    frames_inside_gt_1mm=int((depth > 0.001).sum()),
                )
            )
            if variant == "candidate":
                # Smooth upper envelope of corrections prevents crossing a folded thin sheet.
                t = np.arange(len(local))
                g = ease(np.minimum((t - b + 33) / 24, (e + 33 - t) / 24))
                if version == "surface-sheet":
                    g = np.maximum(g, (depth > 0.0005).astype(float))
                    top = np.minimum(top, 0.064)
                else:
                    top = np.minimum(top, 0.024)
                span, sigma = (7, 1.5) if version == "surface-sheet" else (5, 1.0)
                width = gaussian_filter1d(maximum_filter1d(top * g, span), sigma)
                dz = np.maximum(width, top * g) + 0.00025 * g
                w["local"] = translate_wrist(
                    human,
                    side,
                    w["local"],
                    w["world_transform"],
                    M[:, :3, 2] * dz[:, None],
                )
            if variant == "after":
                sparse = Hand(human, side, w["local"], w["world_transform"])
                result[side] = dict(after=metrics(sparse, sparse.local, [c]))
        report[variant] = ROW
    (out / "faces.json").write_text(json.dumps(report))
    np.savez_compressed(out / "worker.npz", **w)
    (out / "retarget.json").write_text(json.dumps(info))
    (out / "fit.json").write_text(json.dumps(result))
    r = json.load(open(src / "surface-audit.json"))
    r["after"] = evaluate(key, out, parts, table)
    (out / "surface-audit.json").write_text(json.dumps(r))
    print(key, report, r["after"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
