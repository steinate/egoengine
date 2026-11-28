"""Move a resting clavicle out of the recorded robot head camera's near field."""

from refit import *
from scipy.spatial.transform import Rotation

k = "push_the_storagefurniture_left_arm_top"
c = read(reg / k / "config.json")
dest = root / "trial" / k
h = Rig(run)
prev = root / "final" / k
d = dict(np.load(prev / "worker.npz"))
loc = d["local"]
g = h.fk(loc, d["world_transform"])
native = make_model(
    "sort_the_rubbish_1l1r",
    dict(np.load(reg / "sort_the_rubbish_1l1r/worker.npz")),
    mesh_mode="source",
)
L, faces, sides, kinds = native[:4]
faces = faces[sides == 1]
ix, faces = np.unique(faces, return_inverse=True)
faces = faces.reshape(-1, 3)
body = L[ix]
hand = sparse.load_npz(root / "R.npz")
cam = dict(np.load(reg / k / "views/tasks/extrinsics.npz"))
tablegeo = table(c["views"]["tasks"]["input"])
ids, fw = arm(h, loc, g, "R")
q = params(h, loc, ids)
Q = q[0].copy()


def projection(V, i, near, far):
    T = cam["T_camera_cv_from_world"][i]
    fx, fy, cx, cy = cam["K_fx_fy_cx_cy"][i]
    x, y, z = (V @ T[:3, :3].T + T[:3, 3]).T
    return np.stack(
        (
            fx * x + cx * z,
            (640 - cx) * z - fx * x,
            fy * y + cy * z,
            (360 - cy) * z - fy * y,
            z - near,
            far - z,
        ),
        1,
    )


def metric(p, i):
    G = p[:, :3, :].transpose(0, 2, 1).reshape(-1, 3)
    V = body @ G
    P = projection(V, i, 0.012, 0.20)
    # Broad phase over native triangles includes faces spanning the calibrated near plane.
    over = (P[faces].max(1).min(1) > 0).sum()
    H = projection(hand @ G, i, 0.015, 99.0)
    return int(over), float(H.max(0).min()), plane_cloud(hand, tablegeo, p)


offers = []
for cl in [-9, -4, 0, 6, 12, 20, 28, 37]:
    for cz in [-23, -15, -7, 0, 8, 16, 23]:
        for add in [-0.26, 0, 0.26]:
            qq = Q.copy()
            qq[:2] = np.deg2rad([cl, cz])
            qq[2] += add
            l = loc[:1].copy()
            l[:, ids, :3, :3] = h.rest[ids, :3, :3] @ mats(qq[None])
            p = h.fk(l, d["world_transform"])[0]
            over, v, tab = metric(p, 0)
            cost = (
                over + max(0, v) * 100 + max(0, 0.003 - tab) * 8000 + np.linalg.norm(qq - Q) * 0.25
            )
            offers.append((cost, qq))
for cost, qq in sorted(offers, key=lambda a: a[0])[:30]:
    l = loc.copy()
    l[:, ids, :3, :3] = h.rest[ids, :3, :3] @ mats((q + (qq - Q)))
    gg = h.fk(l, d["world_transform"])
    rows = np.array([metric(G, i) for i, G in enumerate(gg)])
    if rows[:, 0].max() or rows[:, 1].max() >= 0 or rows[:, 2].min() < 0:
        continue
    scores, _ = measure(h, l, np.arange(len(l)) / 30)
    if (scores - h.cap).max() > 0.08 or max(abs(humeral(h, l, "R"))) > 90:
        continue
    dest.mkdir(parents=True, exist_ok=True)
    d["local"] = l
    np.savez_compressed(dest / "worker.npz", **d)
    qa = read(prev / "idle.json")
    qa["sides"]["R"].update(
        park_rad=qq.tolist(), near_camera_triangles=int(rows[:, 0].max()), verified_to_depth_m=0.2
    )
    write(dest / "idle.json", qa)
    write(
        dest / "axes.json",
        dict(worker=sha(dest / "worker.npz"), before=evaluate(h, loc), after=evaluate(h, l)),
    )
    print("CLEAR", qq, rows.max(0))
    break
else:
    print("NO PLAIN SOLUTION", offers and min(x[0] for x in offers))
