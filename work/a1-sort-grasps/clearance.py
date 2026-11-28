"""Check approach and release as well as the held interval on each item's recorded pose."""

from extract_mesh import (
    RUN,
    ROOT,
    REG,
    Rig,
    read,
    write,
    Usd,
    UsdGeom,
    triangles,
    skin_points,
)
from grip import Surface
from scipy.spatial import ConvexHull
from pathlib import Path
import sys, numpy as np


def check(k):
    dr = ROOT / "final" / k
    q = read(dr / "recipe.json")
    cfg = read(ROOT / "seed" / k / "config.json")
    stage = Usd.Stage.Open(cfg["source_scene"])
    pr = stage.GetPrimAtPath("/World/table")
    xf = np.asarray(UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0)).T
    v = triangles(pr).reshape(-1, 3) @ xf[:3, :3].T + xf[:3, 3]
    zmax = v[:, 2].max()
    top = v[v[:, 2] > zmax - 0.004]
    planes = ConvexHull(top[:, :2]).equations
    h = Rig(RUN)
    reports = {}
    for lbl, src in [
        ("before", ROOT / "seed" / k / "worker.npz"),
        ("after", dr / "worker.npz"),
    ]:
        d = np.load(src)
        g = h.fk(d["local"], d["world_transform"])
        r = {}
        reports[lbl] = r
        for s in "LR":
            worst = 0
            worstframe = 0
            hits = 0
            for i in range(0, len(g), 16):
                pp = skin_points(RUN, s, g[i : i + 16], slice(None))
                edge = (pp[:, :, :2] @ planes[:, :2].T + planes[:, 2]).max(-1)
                dep = np.maximum(0, np.minimum(-edge, zmax - pp[:, :, 2])).max(1)
                if dep.max() > worst:
                    worst = dep.max()
                    worstframe = i + int(dep.argmax())
                hits += int((dep > 0.003).sum())
            r[s] = dict(
                table_depth_mm=float(worst * 1000),
                frame=worstframe,
                frames_above_3mm=hits,
            )
        for e in q["events"]:
            b = e["start"]
            last = e["end_exclusive"]
            s = e["side"]
            m = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
            inv = np.linalg.inv(m["T"])
            surface = Surface(m["tri"])
            res = {}
            for label, i, z in [
                ("approach", max(0, b - 45), b),
                ("hold", b, last),
                ("release", last, min(len(g), last + 45)),
            ]:
                depth = []
                for j in range(i, z, 12):
                    je = min(j + 12, z)
                    pp = skin_points(RUN, s, g[j:je], slice(None))
                    p = (
                        pp @ inv[j:je, :3, :3].transpose(0, 2, 1)
                        + inv[j:je, None, :3, 3]
                    )
                    depth.extend(np.maximum(0, -surface.sdf(p).min(1)) * 1000)
                depth = np.array(depth)
                res[label] = dict(
                    peak_mm=float(depth.max()),
                    peak_frame=int(i + depth.argmax()),
                    above_3mm=int((depth > 3).sum()),
                )
            r[e["object"]] = res
    write(dr / "clearance.json", reports)
    print(
        k,
        [
            (
                (key, round(v.get("table_depth_mm", 0), 1))
                if key in "LR"
                else (key, [round(d["peak_mm"], 1) for d in v.values()])
            )
            for key, v in reports["after"].items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    check(sys.argv[1])
