from common import *
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull
from verify import triangles
from contact import skin_points


def profile(k):
    cfg = config(k)
    v = cfg["default_view"]
    m = cfg["views"][v]["input"]
    stage = Usd.Stage.Open(m["stage"])
    prim = stage.GetPrimAtPath("/World/Mechanism/instance/contact_link")
    xf = UsdGeom.Xformable(prim)
    n = m["frames"]
    X = np.array([np.asarray(xf.ComputeLocalToWorldTransform(i)).T for i in range(n)])
    tri = apply(X[0], triangles(prim))
    p = tri.reshape(-1, 3)
    xy = p[:, :2]
    hull = xy[ConvexHull(xy).vertices]
    d = np.roll(hull, -1, axis=0) - hull
    d = d / np.linalg.norm(d, axis=1)[:, None]
    per = np.column_stack([-d[:, 1], d[:, 0]])
    w = np.ptp(xy @ d.T, axis=0)
    t = np.ptp(xy @ per.T, axis=0)
    j = np.argmin(w * t)
    u = d[j] if w[j] >= t[j] else per[j]
    # Distinguish the hinge from the free edge using the relative door motion.
    rel = X @ np.linalg.inv(X[0])
    base = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Mechanism"))
    B = np.stack([np.asarray(base.ComputeLocalToWorldTransform(i)).T for i in range(n)])
    mov = B[0] @ np.linalg.inv(B) @ rel
    j = np.argmax(np.linalg.norm(mov[:, :2, :2] - np.eye(2), axis=(1, 2)))
    hinge = np.linalg.lstsq(np.eye(2) - mov[j, :2, :2], mov[j, :2, 3], rcond=None)[0]
    if (xy.mean(0) - hinge) @ u < 0:
        u = -u
    normal = np.array([-u[1], u[0]])
    direction = (apply(mov[j], p.mean(0)) - p.mean(0))[:2]
    if (normal @ direction) * (1 if k.startswith("open") else -1) < 0:
        normal = -normal
    axes = np.eye(3)
    axes[:2, :2] = np.stack([u, normal], 1)
    origin = (p @ axes).min(0) @ axes.T
    F = np.eye(4)
    F[:3, :3] = axes
    F[:3, 3] = origin
    T = rel @ F
    local = (tri - origin) @ axes
    h = Rig(RUN)
    d = np.load(REG / k / "worker.npz")
    g = h.fk(d["local"], d["world_transform"])
    event = door_event(cfg)
    s = event["side"][0].upper()
    pads = skin_points(RUN, s, g)
    inv = np.linalg.inv(T)
    pl = pads @ inv[:, :3, :3].transpose(0, 2, 1) + inv[:, None, :3, 3]
    dest = ROOT / "profiles" / k
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "model.npz", T=T, tri=local, pads=pl)
    write(
        dest / "source.json",
        dict(
            side=s,
            window=[event["start"], event["end_exclusive"]],
            source_stage=m["stage"],
            sha256=cfg["views"][v]["stage_sha256"],
            source=read(Path(m["original"]) / "scene-check.json")["joint_fit"]["info"],
        ),
    )


if __name__ == "__main__":
    for k in keys():
        profile(k)
