"""Intersect distal hand/forearm skin edges with stationary torso triangles and the opposite hand."""

from cloth_sweep import *
from pxr import UsdSkel
import hashlib


def hand_topology(a):
    # Reuse the exact USD-to-native-skin identity calculation, retaining triangles for paired tests.
    st = Usd.Stage.Open(
        str(
            RUN
            / "human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd"
        )
    )
    sk = UsdSkel.Skeleton(st.GetPrimAtPath("/Worker/Worker"))
    root = UsdSkel.Root(st.GetPrimAtPath("/Worker"))
    m = UsdGeom.Mesh(st.GetPrimAtPath("/Worker/CC_Base_Body/CC_Base_Body/CC_Base_Body"))
    cache = UsdSkel.Cache()
    cache.Populate(root, Usd.PrimDefaultPredicate)
    q = cache.GetSkinningQuery(m.GetPrim())
    raw = np.asarray(m.GetPointsAttr().Get())
    geom = np.asarray(q.GetGeomBindTransform()).T
    pos = (raw @ geom[:3, :3].T + geom[:3, 3]) * 0.01
    bind = np.asarray(sk.GetBindTransformsAttr().Get()).transpose(0, 2, 1).copy()
    bind[:, :3, 3] *= 0.01
    s = a.skin
    B = bind[s["ids"][: a.count]]
    p = (
        (
            (B[:, :, :3, :3] @ s["offset"][: a.count, :, :, None]).squeeze(-1)
            + B[:, :, :3, 3]
        )
        * s["weight"][: a.count, :, None]
    ).sum(1)
    _, ix = cKDTree(pos).query(p)
    lookup = np.full(len(raw), -1)
    lookup[ix] = np.arange(len(ix))
    counts = np.asarray(m.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(m.GetFaceVertexIndicesAttr().Get())
    start = np.cumsum(np.r_[0, counts[:-1]])
    faces = []
    for j in range(1, counts.max() - 1):
        i = start[counts > j + 1]
        faces.extend(indices[np.stack([i, i + j, i + j + 1], 1)])
    faces = np.array(faces)
    hand = lookup[faces]
    hand = hand[(hand >= 0).all(1)]
    # Torso vertices whose skin weights are independent of arm motion.
    ji, jw = q.ComputeJointInfluences()
    w = np.asarray(jw).reshape(-1, q.GetNumInfluencesPerComponent())
    skeleton = list(sk.GetJointsAttr().Get())
    ii = np.array([skeleton.index(k) for k in q.GetJointOrder() or skeleton])[
        np.asarray(ji).reshape(w.shape)
    ]
    torso = np.array(
        [
            not any("/" + s + "_Clavicle" in a.h.names[j] for s in "LR")
            for j in range(len(a.h.names))
        ]
    )
    lower = np.array(
        [
            not any("/" + s + "_Thigh" in a.h.names[j] for s in "LR")
            for j in range(len(a.h.names))
        ]
    )
    keep = ((torso[ii] & lower[ii]) * w).sum(1) > 0.999
    f = faces[keep[faces].all(1)]
    world = a.world.cpu().numpy()
    g = a.body[0].cpu().numpy().copy()
    for j, par in enumerate(a.h.parents):
        g[j] = (world if par < 0 else g[par]) @ g[j]
    mat = g @ np.linalg.inv(bind)
    obj = sum(
        w[:, j, None]
        * ((mat[ii[:, j], :3, :3] @ pos[..., None])[..., 0] + mat[ii[:, j], :3, 3])
        for j in range(w.shape[1])
    )
    return hand, obj[f].astype("f4")


def intersect(p, q, scene, lo, hi):
    mask = ((np.maximum(p, q) > lo) & (np.minimum(p, q) < hi)).all(1)
    if not np.any(mask):
        return 0.0
    _, depth = ray_hits(scene, p[mask], q[mask])
    return float(depth.max(initial=0))


def run(h, k):
    dr = HERE / k
    z = np.load(dr / "worker.npz")
    data = []
    for side in "LR":
        a = ArmSkin(h, side, z["local"], z["world_transform"], True)
        f, core = hand_topology(a)
        ix, fi = np.unique(f, return_inverse=True)
        f = fi.reshape(-1, 3)
        edges = np.unique(
            np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]]), axis=1),
            axis=0,
        )
        vs = np.concatenate(
            [
                a.vertices(slice(i, i + 24), coef=a.coeff[:, ix].contiguous())[0]
                .cpu()
                .numpy()
                for i in range(0, len(z["local"]), 24)
            ]
        )
        data.append((vs, f, edges))
    torso = mesh_scene(core)
    clo, chi = core.min((0, 1)), core.max((0, 1))
    depth = []
    for i in range(len(z["local"])):
        hands = []
        worst = 0.0
        for vs, f, ed in data:
            v = vs[i]
            p, q = v[ed[:, 0]], v[ed[:, 1]]
            worst = max(worst, intersect(p, q, torso, clo, chi))
            hands.append((p, q, v[f], v.min(0), v.max(0)))
        if (
            np.minimum(hands[0][4], hands[1][4]) >= np.maximum(hands[0][3], hands[1][3])
        ).all():
            for a, b in ((0, 1), (1, 0)):
                p, q, _, _, _ = hands[a]
                _, _, tri, lo, hi = hands[b]
                worst = max(worst, intersect(p, q, mesh_scene(tri), lo, hi))
        depth.append(worst)
    out = dict(
        worker_sha256=hashlib.sha256((dr / "worker.npz").read_bytes()).hexdigest(),
        scope="body skin hand/forearm against stationary torso skin and opposite hand/forearm; native frames",
        max_edge_crossing_mm=round(max(depth) * 1000, 2),
        deep_frames=int(np.sum(np.array(depth) > 0.002)),
        passed=bool(max(depth) <= 0.002),
    )
    write(dr / "self_collision-verdict.json", out)
    print(k, out["deep_frames"], flush=True)


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:] or [r["key"] for r in read(LAYOUT / "tasks.json")]:
        try:
            run(h, k)
        except Exception:
            import traceback

            traceback.print_exc()
