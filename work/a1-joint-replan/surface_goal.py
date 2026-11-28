"""Pick the closest rendered distal patch and constrain it to the moving surface."""

from pathlib import Path
import numpy as np
import open3d as o3
from verify import Geometry, windows
from joints import read
from pxr import Usd, UsdGeom


def connect(run, m, side, arm, ids, local_source):
    geom = Geometry(run, m)
    skin, _ = arm.vertices(ids)
    cloud = skin.detach().cpu().numpy()
    idx = []
    vertices = []
    goals = []
    for e in windows(m):
        if e["side"][0].upper() != side:
            continue
        a = e.get("begin", e.get("start", 0))
        b = e.get("end", e.get("end_exclusive", len(local_source)))
        times = np.flatnonzero((ids >= a) & (ids < b))
        if not len(times):
            continue
        digits = list(e.get("digits", range(5)))
        dom = [arm.js[6 + 3 * v] for v in digits]
        eligible = np.flatnonzero(np.isin(arm.dom, dom))
        if "vertex" in e:
            fit = read(Path(m["layout"]) / "fit.json")
            stage = Usd.Stage.Open(fit["source"])
            points = UsdGeom.Mesh(
                stage.GetPrimAtPath("/root/model/triangles")
            ).GetPointsAttr()
            for ii in times:
                target = np.asarray(
                    points.Get(int(local_source[ids[ii]]) + 1)[int(e["vertex"])]
                )
                err = np.linalg.norm(cloud[ii, eligible] - target, axis=1)
                j = err.argmin()
                idx.append(ii)
                vertices.append(eligible[j])
                goals.append(target)
        else:
            scene, T = geom.get(e)
            for ii in times:
                frame = ids[ii]
                if scene is None:
                    tri, mat = T
                    mesh = o3.t.geometry.RaycastingScene(nthreads=1)
                    P = mat[frame]
                    v = tri.reshape(-1, 3) @ P[:3, :3].T + P[:3, 3]
                    mesh.add_triangles(
                        np.ascontiguousarray(v, "f"),
                        np.arange(len(v), dtype="uint32").reshape(-1, 3),
                    )
                    inv = np.eye(4)
                else:
                    mesh = scene
                    inv = T[frame]
                pts = cloud[ii, eligible] @ inv[:3, :3].T + inv[:3, 3]
                near = mesh.compute_closest_points(
                    o3.core.Tensor(np.ascontiguousarray(pts, "f")), nthreads=1
                )["points"].numpy()
                j = np.linalg.norm(pts - near, axis=1).argmin()
                idx.append(ii)
                vertices.append(eligible[j])
                goals.append(np.linalg.solve(inv[:3, :3], near[j] - inv[:3, 3]))
    return np.array(idx, int), np.array(vertices, int), np.asarray(goals)
