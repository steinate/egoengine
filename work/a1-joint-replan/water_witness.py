"""Inspect registered skin patches on the connected watering-can handle region."""

from pathlib import Path
import sys, numpy as np, open3d as o3
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from joints import Rig, read, write
from verify import Geometry, windows
from contact import skin_points


def study(run, out):
    key = "watering_plants_right_arm"
    m = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    root = run / "a1-joint-replan"
    rig = Rig(run)
    ev = windows(m)[0]
    geom = Geometry(run, m)
    sc, coords = geom.get(ev)
    assert sc is None
    tri, T = coords
    m0 = T[ev["begin"]]
    xyz = tri @ m0[:3, :3].T + m0[:3, 3]
    pts, ii = np.unique(np.round(xyz.reshape(-1, 3), 6), axis=0, return_inverse=True)
    ii = ii.reshape(-1, 3)
    w = np.concatenate([ii[:, [0, 1]], ii[:, [1, 2]], ii[:, [2, 0]]])
    w = np.unique(np.sort(w, axis=1), axis=0)
    G = coo_matrix(
        (np.linalg.norm(pts[w[:, 0]] - pts[w[:, 1]], axis=1), (w[:, 0], w[:, 1])),
        shape=(len(pts), len(pts)),
    ).tocsr()
    d = np.load(m["worker"])
    glob = rig.fk(d["local"], d["world_transform"])
    pads = skin_points(run, "R", glob)
    mr = (ev["begin"] + ev["end"]) // 2
    local = (pads[mr] - T[mr, :3, 3]) @ np.linalg.inv(T[mr, :3, :3]).T
    oldpad = local @ m0[:3, :3].T + m0[:3, 3]
    localtarget = np.asarray(ev["local_contact"])
    target = m0[:3, :3] @ localtarget + m0[:3, 3]
    s = np.linalg.norm(pts - target, axis=1).argmin()
    dist = dijkstra(G, directed=False, indices=s)
    print(
        "bounds",
        np.ptp(pts, axis=0),
        "gap source local_contact to mesh",
        np.linalg.norm(pts[s] - target),
        "pad distance to anchor",
        np.linalg.norm(oldpad - target, axis=1),
        "component",
        sum(np.isfinite(dist)),
        len(pts),
        flush=True,
    )
    np.savez(out, points=pts, tri=ii, geodesic=dist, oldpad=oldpad, target=target)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    study(run, run / "a1-joint-replan/water-inspect.npz")
