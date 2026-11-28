"""Recover the completed fitted joint transforms from the saved unprojected checkpoint."""

from extract_mesh import RUN, ROOT, read, write, Rig, skin_points
from grip import Surface
from polish import restore
import hashlib, numpy as np

k = "sort_the_rubbish_1l2r"
root = ROOT / "final" / k
d = dict(np.load(root / "unprojected.npz"))
h = Rig(RUN)
r = read(root / "recipe.json")
for s in "LR":
    ids = {
        h.idx(s + "_" + x)
        for x in ["Clavicle", "Upperarm", "Forearm", "Hand"]
        + [
            f + str(i)
            for f in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
            for i in [1, 2, 3]
        ]
    }
    restore(h, d["local"], s, ids)
e = r["events"][-1]
m = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
prior = np.load(root / "pass3.npz")
g = h.fk(prior["local"], prior["world_transform"])
b = e["start"]
end = e["end_exclusive"]
iv = np.linalg.inv(m["T"][b:end])
p = skin_points(RUN, "R", g[b:end])[:, 0]
p = (iv[:, :3, :3] @ p[:, :, None])[:, :, 0] + iv[:, :3, 3]
e["targets_object_m"][0] = (
    Surface(m["tri"]).closest(np.median(p, axis=0)[None])[0].tolist()
)
np.savez_compressed(root / "worker.npz", **d)
r["motion_sha256"] = hashlib.sha256((root / "worker.npz").read_bytes()).hexdigest()
write(root / "recipe.json", r)
