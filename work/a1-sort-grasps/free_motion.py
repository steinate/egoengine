"""Smooth travel outside support only, retaining a candidate if contact and table clearance also pass."""

from extract_mesh import *
from grip import Surface
from joints import geo, measure
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from polish import restore
from joint_axes import evaluate
from shoulder import humeral
import hashlib, shutil


def smooth_free(k):
    dr = ROOT / "final" / k
    file = dr / "worker.npz"
    d = dict(np.load(file))
    baseline = d["local"].copy()
    h = Rig(RUN)
    s = "R"
    r = read(dr / "recipe.json")
    events = [e for e in r["events"] if e["side"] == s]
    ids = [h.idx(s + "_" + j) for j in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    poses = baseline[:, ids, :3, :3]
    n = len(poses)
    fr = np.arange(n)
    gap = np.minimum.reduce(
        [
            np.maximum(np.maximum(e["start"] - fr, fr - e["end_exclusive"] + 1), 0)
            for e in events
        ]
    )
    weight = np.clip((gap - 7) / 16, 0, 1)
    weight = weight**2 * (3 - 2 * weight)
    cfg = read(ROOT / "seed" / k / "config.json")
    stage = Usd.Stage.Open(cfg["source_scene"])
    pr = stage.GetPrimAtPath("/World/table")
    xf = np.asarray(UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0)).T
    p = triangles(pr).reshape(-1, 3) @ xf[:3, :3].T + xf[:3, 3]
    top = p[:, 2].max()
    planes = ConvexHull(p[p[:, 2] > top - 0.004, :2]).equations
    fields = []
    for e in events:
        z = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
        fields.append((e, Surface(z["tri"]), np.linalg.inv(z["T"])))
    tm = np.load(REG / k / "views/tasks/extrinsics.npz")["timestamp_s"]
    best = None
    for sig in (0, 2.2, 3.5, 5.0):
        l = baseline.copy()
        if sig:
            u, _, v = np.linalg.svd(
                (1 - weight[:, None, None, None]) * poses
                + weight[:, None, None, None]
                * gaussian_filter1d(poses, sig, axis=0, mode="nearest")
            )
            l[:, ids, :3, :3] = u @ v
            restore(h, l, s, set(ids))
            l[gap < 7] = baseline[gap < 7]
        g = h.fk(l, d["world_transform"])
        w = g[:, h.idx(s + "_Hand")]
        acc = np.linalg.norm(np.diff(w[:, :3, 3], n=2, axis=0), axis=1) * 1000
        limits = np.max(measure(h, l, tm)[0] - h.cap)
        axis = max(v["max_excess_deg"] for v in evaluate(h, l).values())
        omega = geo(w[1:, :3, :3] @ w[:-1, :3, :3].transpose(0, 2, 1)).max()
        if (
            limits > 0.08
            or axis > 0.10
            or omega > 7
            or np.max(abs(humeral(h, l, s))) > 90.02
        ):
            continue
        worst = 0.0
        for i in range(0, n, 32):
            pts = skin_points(RUN, s, g[i : i + 32], slice(None))
            edge = (pts[:, :, :2] @ planes[:, :2].T + planes[:, 2]).max(-1)
            worst = max(worst, np.minimum(-edge, top - pts[:, :, 2]).max())
            for e, surf, inv in fields:
                tt = np.arange(i, i + len(pts))
                active = (tt >= e["start"] - 45) & (tt < e["end_exclusive"] + 45)
                if not active.any():
                    continue
                q = inv[tt[active]]
                pos = pts[active] @ q[:, :3, :3].transpose(0, 2, 1) + q[:, None, :3, 3]
                worst = max(worst, -surf.sdf(pos).min())
        print(
            sig,
            "p95/peak/clearance",
            np.percentile(acc, 95),
            acc.max(),
            worst * 1000,
            flush=True,
        )
        if worst > 0.002995:
            continue
        value = np.percentile(acc, 95) + 0.06 * acc.max()
        if best is None or value < best[0]:
            best = (value, sig, l)
    if best is None or not best[1]:
        return
    if not (dr / "pre-free.npz").exists():
        shutil.copyfile(file, dr / "pre-free.npz")
    d["local"] = best[2]
    np.savez_compressed(file, **d)
    r["free_motion_sigma"] = best[1]
    dg = hashlib.sha256(file.read_bytes()).hexdigest()
    r["motion_sha256"] = dg
    write(dr / "recipe.json", r)
    dest = ROOT / "review/tasks" / k / "input.json"
    meta = read(dest)
    meta.update(worker=str(file), worker_sha256=dg)
    write(dest, meta)


if __name__ == "__main__":
    smooth_free(sys.argv[1])
