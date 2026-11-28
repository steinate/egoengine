"""Project native finger axes and select the least table clearance offset that retains opposing contact."""

from extract_mesh import *
from grip import Surface
from joints import exp, logrot, geo
from joint_axes import evaluate
from polish import restore
from scipy.spatial import ConvexHull
import hashlib, shutil


def finish(k):
    dr = ROOT / "final" / k
    r = read(dr / "recipe.json")
    d = dict(np.load(dr / "worker.npz"))
    h = Rig(RUN)
    for s in "LR":
        affected = {
            h.idx(j)
            for j, v in evaluate(h, d["local"]).items()
            if j.startswith(s + "_") and v["max_excess_deg"] > 0.05
        }
        if affected:
            restore(h, d["local"], s, affected)
    e = next(e for e in r["events"] if e["object"] == "pick_object_right")
    b = e["start"]
    end = e["end_exclusive"]
    s = "R"
    c = next(c for c in r["clearance_offsets"] if c["phase"] == "table")
    x = c["start"]
    y = c["end_exclusive"]
    old = np.load(dr / "pre-clear.npz")["local"][x:y]
    new = d["local"][x:y].copy()
    m = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
    inv = np.linalg.inv(m["T"][b:end])
    surf = Surface(m["tri"])
    dom = np.load(RUN / "a1-joint-replan/skin-R.npz")["dom"]
    scene = Usd.Stage.Open(read(ROOT / "seed" / k / "config.json")["source_scene"])
    table = scene.GetPrimAtPath("/World/table")
    xf = np.asarray(UsdGeom.Xformable(table).ComputeLocalToWorldTransform(0)).T
    pp = triangles(table).reshape(-1, 3) @ xf[:3, :3].T + xf[:3, 3]
    top = pp[:, 2].max()
    planes = ConvexHull(pp[pp[:, 2] > top - 0.004, :2]).equations
    ids = [h.idx("R_" + i) for i in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    g0 = old[:, ids, :3, :3]
    delta = logrot(g0.swapaxes(-1, -2) @ new[:, ids, :3, :3])
    options = []
    for w in (0.25, 0.38, 0.49, 0.60, 0.72, 0.83, 1.0):
        d["local"][x:y, ids, :3, :3] = g0 @ exp(delta * w)
        g = h.fk(d["local"][b:end], d["world_transform"])
        p = skin_points(RUN, s, g, slice(None))
        sides = (p[:, :, :2] @ planes[:, :2].T + planes[:, 2]).max(-1)
        td = float(np.maximum(0, np.minimum(-sides, top - p[:, :, 2])).max() * 1000)
        p = p @ inv[:, :3, :3].transpose(0, 2, 1) + inv[:, None, :3, 3]
        ds = surf.sdf(p)
        dep = float(max(0, -ds.min()) * 1000)
        mask = []
        for i, n in enumerate(("Thumb", "Index", "Mid", "Ring", "Pinky")):
            j = dom == h.idx(s + "_" + n + "3")
            mask.append(
                (
                    (abs(ds[:, j]) < 0.0045)
                    & (
                        np.linalg.norm(p[:, j] - e["targets_object_m"][i], axis=2)
                        < 0.019
                    )
                ).any(1)
            )
        hits = float(np.mean(mask[0] & (np.sum(mask[1:], axis=0) >= 2)))
        options.append((td, dep, hits, w))
    good = [r for r in options if max(r[:2]) <= 2.98 and r[2] >= 0.95]
    chosen = (
        min(good, key=lambda t: t[3])
        if good
        else min(
            options,
            key=lambda t: max(0, t[0] - 3)
            + max(0, t[1] - 3)
            + max(0, 0.95 - t[2]) * 50,
        )
    )
    w = chosen[3]
    d["local"][x:y, ids, :3, :3] = g0 @ exp(delta * w)
    r["table_correction_fraction"] = w
    file = dr / "worker.npz"
    np.savez_compressed(file, **d)
    dg = hashlib.sha256(file.read_bytes()).hexdigest()
    r["motion_sha256"] = dg
    write(dr / "recipe.json", r)
    dest = ROOT / "review/tasks" / k / "input.json"
    meta = read(dest)
    meta.update(worker=str(file), worker_sha256=dg)
    write(dest, meta)
    print(options, "selected", chosen, flush=True)


if __name__ == "__main__":
    finish(sys.argv[1])
