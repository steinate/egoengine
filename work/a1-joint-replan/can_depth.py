from pathlib import Path
import sys, numpy as np, open3d as o3
from joints import Rig, read
from verify import Geometry, windows
from contact import skin_points

r = Path(sys.argv[1])
root = r / "a1-joint-replan"
k = "sort_the_table_waste"
m = read(r / "a1-recorded-camera/tasks" / k / "input.json")
h = Rig(r)
d = np.load(root / "special/final" / k / "worker.npz")
g = h.fk(d["local"], d["world_transform"])
mesh = np.load(root / "skin-R.npz")
dom = mesh["dom"]
geom = Geometry(r, m)
ids = np.flatnonzero(
    [
        h.names[j].startswith("R_")
        and any(x in h.names[j] for x in ("Thumb", "Index", "Mid", "Ring", "Pinky"))
        for j in dom
    ]
)
xyz = skin_points(r, "R", g, ids)
for ev in windows(m):
    if ev.get("object") not in ("b1", "b11"):
        continue
    scene, T = geom.get(ev)
    b = ev["begin"]
    e = ev["end"]
    best = None
    for fr in np.array_split(np.arange(b, e), 20):
        inv = T[fr]
        p = xyz[fr] @ inv[:, :3, :3].swapaxes(1, 2) + inv[:, None, :3, 3]
        sd = scene.compute_signed_distance(
            o3.core.Tensor(np.ascontiguousarray(p, "f")), nsamples=3
        ).numpy()
        i, j = np.unravel_index(sd.argmin(), sd.shape)
        if best is None or sd[i, j] < best[0]:
            best = (sd[i, j], fr[i], h.names[dom[ids[j]]], p[i, j], ids[j])
    print(ev["object"], best, flush=True)
