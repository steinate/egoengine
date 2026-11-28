"""Capture metric CAD surfaces and the recorded pose of each pickable item."""

from pathlib import Path
import os, sys
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull

RUN = Path.cwd()
ROOT = Path(os.environ.get("A1_SORT_WORK", RUN / "a1-sort-grasps"))
REG = RUN / "a1-slim/published"
sys.path.insert(0, str(RUN / "a1-joint-replan/code"))
from verify import triangles
from joints import Rig, read, write
from contact import skin_points


def profile(key):
    cfg = read(REG / key / "config.json")
    dr = Path(cfg["source_scene"]).parent
    stage = Usd.Stage.Open(str(dr / "replay.usdc"))
    binds = read(dr / "asset-selection.json")["bindings"]
    d = np.load(REG / key / "worker.npz")
    h = Rig(RUN)
    g = h.fk(d["local"], d["world_transform"])
    dest = ROOT / "profiles" / key
    dest.mkdir(parents=True, exist_ok=True)
    for name, path in binds.items():
        if not name.startswith("pick"):
            continue
        pr = stage.GetPrimAtPath("/World/" + name + "/Aligned")
        xf = UsdGeom.Xformable(pr)
        T = np.array(
            [np.asarray(xf.ComputeLocalToWorldTransform(i)).T for i in range(len(g))]
        )
        stretch = T[0, :3, :3].copy()
        tri = triangles(pr) @ stretch.T
        T[:, :3, :3] = T[:, :3, :3] @ np.linalg.inv(stretch)
        assert (
            np.max(abs(T[:, :3, :3].transpose(0, 2, 1) @ T[:, :3, :3] - np.eye(3)))
            < 1e-4
        )
        p = tri.reshape(-1, 3)
        p = np.unique(p.round(6), axis=0)
        hull = ConvexHull(p)
        hp = p[hull.vertices]
        axes = np.linalg.eigh(np.cov(hp.T))[1][:, ::-1]
        dims = np.ptp(hp @ axes, axis=0)
        center = (p.min(0) + p.max(0)) / 2
        C = T[:, :3, :3] @ center + T[:, :3, 3]
        lift = C[:, 2] - C[0, 2]
        starts = cfg["interaction_windows"]
        print(
            key[-4:],
            name,
            Path(path).parent.name,
            "dims",
            np.round(dims * 1000),
            "sphericity",
            round(np.pi ** (1 / 3) * (6 * hull.volume) ** (2 / 3) / hull.area, 3),
            flush=True,
        )
        s = "L" if "left" in name else "R"
        tips = skin_points(RUN, s, g)
        for e in starts:
            if e["side"] != s:
                continue
            b = e["start"]
            end = e["end_exclusive"]
            f = np.arange(b, end, 12)
            print(
                b,
                "z",
                np.round(lift[f] * 100).astype(int),
                "pad distance",
                np.round(np.linalg.norm(tips[f].mean(1) - C[f], axis=1) * 100).astype(
                    int
                ),
                flush=True,
            )
        np.savez_compressed(
            dest / (name + ".npz"),
            tri=tri,
            T=T,
            center=center,
            axes=axes,
            dims=dims,
            asset=path,
        )


if __name__ == "__main__":
    for k in sorted(REG.glob("sort_the_rubbish*")):
        profile(k.name)
