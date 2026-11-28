"""Check the native Worker hand, its target surface, and its recorded grasp window."""

from pathlib import Path
import argparse, json
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates

DIGITS = ("Thumb", "Index", "Mid", "Ring", "Pinky")


def fk(local, parents, world):
    g = np.empty_like(local)
    for j, p in enumerate(parents):
        g[:, j] = (world if p < 0 else g[:, p]) @ local[:, j]
    return g


class Skin:
    def __init__(self, cache, prior, side):
        z = np.load(cache)
        self.triangles = z["tri"]
        ids = z["ids"]
        w = z["weights"]
        self.names = [v.split("/")[-1] for v in prior["names"]]
        self.bones = np.unique(ids[w > 0])
        self.coeff = np.zeros((len(w), len(self.bones), 4))
        for i, b in enumerate(self.bones):
            wt = w * (ids == b)
            self.coeff[:, i, :3] = (wt[:, :, None] * z["offset"]).sum(1)
            self.coeff[:, i, 3] = wt.sum(1)
        self.coef = self.coeff.reshape(len(w), -1)
        self.suffix = side + "_"
        self.digit = []
        self.tip = []
        self.faces = []
        for d in DIGITS:
            js = [self.names.index(self.suffix + d + str(i)) for i in (1, 2, 3)]
            keep = (w * np.isin(ids, js)).sum(1) > 0.55
            self.digit.append(np.flatnonzero(keep))
            self.tip.append(np.flatnonzero((w * (ids == js[-1])).sum(1) > 0.65))
            self.faces.append(z["tri"][keep[z["tri"]].all(1)])

    def points(self, g):
        return (
            self.coef @ g[self.bones, :3, :].transpose(0, 2, 1).reshape(-1, 3)
        ) * 1000


def edges(a, b):
    e1 = b[:, 1] - b[:, 0]
    e2 = b[:, 2] - b[:, 0]
    edge = np.roll(a, -1, axis=1) - a
    p = np.cross(edge, e2[:, None])
    det = (p * e1[:, None]).sum(2)
    valid = abs(det) > 1e-9
    inv = 1 / np.where(valid, det, 1)
    rel = a - b[:, :1]
    u = inv * (rel * p).sum(2)
    q = np.cross(rel, e1[:, None])
    v = inv * (edge * q).sum(2)
    t = inv * (q * e2[:, None]).sum(2)
    return (valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)).any(1)


def hits(a, b):
    ca = a.mean(1)
    cb = b.mean(1)
    ra = np.linalg.norm(a - ca[:, None], axis=2).max(1)
    rb = np.linalg.norm(b - cb[:, None], axis=2).max(1)
    q = cKDTree(cb).query_ball_point(ca, ra + rb.max())
    ia = np.repeat(np.arange(len(q)), [len(v) for v in q])
    ib = np.fromiter((v for group in q for v in group), int)
    if len(ia) == 0:
        return 0
    aa = a[ia]
    bb = b[ib]
    ok = ((aa.min(1) <= bb.max(1)) & (bb.min(1) <= aa.max(1))).all(1)
    return int((edges(aa[ok], bb[ok]) | edges(bb[ok], aa[ok])).sum())


def field_data(path):
    z = np.load(path)
    grid = z["dist"].T.astype(float) * 1000
    lo = z["lo"] * 1000
    scale = (np.asarray(grid.shape) - 1) / ((z["hi"] - z["lo"]) * 1000)

    def sdf(x):
        q = (x - lo) * scale
        clip = q.clip(0, np.array(grid.shape) - 1)
        return map_coordinates(grid, clip.T, order=1) + np.linalg.norm(
            (q - clip) / scale, axis=1
        )

    return z["T"], sdf


def audit(g, skin, field, b, e, stride):
    T, sdf = field_data(field)
    rows = []
    for f in range(b, e, stride):
        v = skin.points(g[f])
        q = (v - T[f, :3, 3] * 1000) @ T[f, :3, :3]
        ds = sdf(q)
        rows.append(
            [
                hits(v[skin.faces[1]], v[skin.faces[2]]),
                ds.min(),
                *[abs(ds[idx]).min() for idx in skin.tip],
            ]
        )
    vals = np.array(rows)
    return dict(
        samples=len(rows),
        stride=stride,
        index_middle_intersection_frames=int((vals[:, 0] > 0).sum()),
        penetration_mm=round(max(0, -float(vals[:, 1].min())), 2),
        fingertip_gap_p95_mm=np.round(
            np.percentile(vals[:, 2:], 95, axis=0), 2
        ).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "release", "prior", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    prior = np.load(a.prior)
    report = []
    for row in json.loads((a.cache / "inventory.json").read_text()):
        key = row["task"]
        obj = row["object"]
        side = row["side"]
        field = a.cache / "a1-hoi-quality" / key / "objects" / str(obj) / "field.npz"
        if not field.exists():
            continue
        path = a.release / key / "worker.npz"
        d = np.load(path)
        g = fk(d["local"], prior["parents"], d["world_transform"])
        sk = Skin(a.cache / "a1-slender-grip" / ("skin-" + side + ".npz"), prior, side)
        result = audit(g, sk, field, row["start"], row["stop"], a.stride)
        print(key, side, obj, result, flush=True)
        report.append(dict(**row, **result))
    a.output.write_text(json.dumps(report, indent=2))
