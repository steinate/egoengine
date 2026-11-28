"""Intersect true Worker hand skin edges with moving cloth triangles at native source frames."""

from cloth_audit import *
from pxr import UsdSkel
import open3d as o3d
from scipy.spatial import cKDTree
from objects import mesh_scene


def hand_edges(a):
    st = Usd.Stage.Open(
        str(
            RUN
            / "human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd"
        )
    )
    sk = UsdSkel.Skeleton(st.GetPrimAtPath("/Worker/Worker"))
    mesh = UsdGeom.Mesh(
        st.GetPrimAtPath("/Worker/CC_Base_Body/CC_Base_Body/CC_Base_Body")
    )
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(st.GetPrimAtPath("/Worker")), Usd.PrimDefaultPredicate)
    binding = cache.GetSkinningQuery(mesh.GetPrim())
    geom = np.asarray(binding.GetGeomBindTransform()).T
    v = (np.asarray(mesh.GetPointsAttr().Get()) @ geom[:3, :3].T + geom[:3, 3]) * 0.01
    m = np.asarray(sk.GetBindTransformsAttr().Get()).transpose(0, 2, 1).copy()
    m[:, :3, 3] *= 0.01
    s = a.skin
    mat = m[s["ids"][: a.count]]
    p = (mat[:, :, :3, :3] @ s["offset"][: a.count, :, :, None]).squeeze(-1) + mat[
        :, :, :3, 3
    ]
    p = (p * s["weight"][: a.count, :, None]).sum(1)
    gap, idx = cKDTree(v).query(p)
    assert gap.max() < 0.00005
    match = np.full(len(v), -1)
    match[idx] = np.arange(len(idx))
    count = np.array(mesh.GetFaceVertexCountsAttr().Get())
    ii = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    start = np.cumsum(np.r_[0, count[:-1]])
    faces = []
    for j in range(1, count.max() - 1):
        k = start[count > j + 1]
        f = match[ii[np.stack([k, k + j, k + j + 1], 1)]]
        faces.extend(f[(f >= 0).all(1)])
    f = np.array(faces)
    return np.unique(
        np.sort(np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]])), axis=1), axis=0
    )


def ray_hits(scene, p, q):
    delta = q - p
    rays = o3d.core.Tensor(np.ascontiguousarray(np.c_[p, delta], dtype=np.float32))
    hit = scene.cast_rays(rays, nthreads=2)
    t = hit["t_hit"].numpy()
    normal = hit["primitive_normals"].numpy()
    finite = t < 1
    # Require actual penetration on both sides of the triangle tangent plane, in metric units.
    depth = np.minimum(t[finite], 1 - t[finite]) * abs(
        np.einsum("ij,ij->i", normal[finite], delta[finite])
    )
    i = np.where(finite)[0]
    return i, depth


def sweep(h, key):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    z = np.load(dr / "worker.npz")
    st = Usd.Stage.Open(fit["source"])
    m = UsdGeom.Mesh(st.GetPrimAtPath("/root/model/triangles"))
    f = np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    hands = []
    for side in "LR":
        a = ArmSkin(h, side, z["local"], z["world_transform"], True)
        ed = hand_edges(a)
        u, ii = np.unique(ed, return_inverse=True)
        ed = ii.reshape(-1, 2)
        v = np.concatenate(
            [
                a.vertices(slice(i, i + 24), coef=a.coeff[:, u].contiguous())[0]
                .cpu()
                .numpy()
                for i in range(0, len(a.body), 24)
            ]
        )
        hands.append((v, ed))
    reports = []
    for i in range(len(z["local"])):
        cloth = np.asarray(m.GetPointsAttr().Get(i + 1))
        lo, hi = cloth.min(0) - 0.006, cloth.max(0) + 0.006
        scene = None
        worst = 0.0
        count = 0
        for v, edge in hands:
            p, q = v[i, edge[:, 0]], v[i, edge[:, 1]]
            mask = ((np.maximum(p, q) >= lo) & (np.minimum(p, q) <= hi)).all(1)
            if not mask.any():
                continue
            if scene is None:
                scene = mesh_scene(cloth[f])
            hits, dist = ray_hits(scene, p[mask], q[mask])
            count += int((dist > 0.002).sum())
            worst = max(worst, float(dist.max(initial=0)))
        reports.append((worst, count))
    vv = np.array(reports)
    out = dict(
        test="native skin edges vs cloth triangles at every source frame",
        deep_crossing_frames=int((vv[:, 0] > 0.002).sum()),
        worst_depth_mm=float(vv[:, 0].max() * 1000),
        worst_frame=int(vv[:, 0].argmax()),
        frames=len(vv),
        passed=bool(vv[:, 0].max() <= 0.002),
    )
    write(dr / "cloth-crossing.json", out)
    print(key, out, flush=True)


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:]:
        sweep(h, k)
