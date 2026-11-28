from pathlib import Path
import ctypes, sys
import numpy as np
from scipy import sparse
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom, UsdSkel

RUN = Path.cwd()
WORK = RUN / "a1-sort-posture"
REG = RUN / "a1-slim/published"
sys.path.insert(0, str(RUN / "a1-sort-grasps"))
from extract_mesh import triangles, Rig, read, write

sys.path.insert(0, str(WORK))
from worker_skin import bind_worker


def make_model(k, data, garments=False, mesh_mode=None, sleeve_start=None):
    pinned = WORK / k / "posture-seed-config.json"
    cfg = read(pinned if pinned.exists() else REG / k / "config.json")
    m = cfg["views"]["tasks"]["input"]
    z = np.load(REG / k / "views/tasks/extrinsics.npz")
    scene = Usd.Stage.CreateInMemory()
    mode = m.get("ego_mesh") if mesh_mode is None else mesh_mode
    pose = bind_worker(
        RUN,
        scene,
        data,
        full_body=garments,
        forearms_only=mode == "forearms",
        both_sleeves=mode == "both_sleeves",
        sleeve_start=(
            m.get("sleeve_start", 0.25) if sleeve_start is None else sleeve_start
        ),
    )
    pose(0)
    native = Usd.Stage.Open(
        str(
            RUN
            / "human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd"
        )
    )
    sk = UsdSkel.Skeleton(native.GetPrimAtPath("/Worker/Worker"))
    js = list(sk.GetJointsAttr().Get())
    names = np.array([str(s).split("/")[-1] for s in js])
    inv = np.linalg.inv(np.asarray(sk.GetBindTransformsAttr().Get()).transpose(0, 2, 1))
    cache = UsdSkel.Cache()
    cache.Populate(
        UsdSkel.Root(native.GetPrimAtPath("/Worker")), Usd.PrimDefaultPredicate
    )
    G = Rig(RUN).fk(data["local"][:1], data["world_transform"])[0]
    parts = []
    faces = []
    sides = []
    kinds = []
    labels = []
    off = 0
    for p in Usd.PrimRange(scene.GetPrimAtPath("/World/Worker")):
        if not p.IsA(UsdGeom.Mesh):
            continue
        me = UsdGeom.Mesh(p)
        if me.ComputeVisibility() == "invisible":
            continue
        if garments and not any(
            x in str(p.GetPath()) for x in ("Field_Jacket", "V_Neck_Scrub_Shirt")
        ):
            continue
        src = native.GetPrimAtPath(str(p.GetPath())[6:])
        skin = cache.GetSkinningQuery(src)
        ii, ww = skin.ComputeJointInfluences()
        w = np.asarray(ww).reshape(-1, skin.GetNumInfluencesPerComponent())
        joints = np.array([js.index(s) for s in (skin.GetJointOrder() or js)])[
            np.asarray(ii).reshape(w.shape)
        ]
        raw = np.asarray(UsdGeom.Mesh(src).GetPointsAttr().Get())
        X = np.asarray(skin.GetGeomBindTransform()).T
        v = raw @ X[:3, :3].T + X[:3, 3]
        face = np.asarray(me.GetFaceVertexIndicesAttr().Get())
        nn = np.asarray(me.GetFaceVertexCountsAttr().Get())
        head = np.cumsum(np.r_[0, nn[:-1]])
        tri = np.concatenate(
            [
                np.stack([face[b], face[b + t], face[b + t + 1]], 1)
                for t in range(1, nn.max() - 1)
                for b in [head[nn > t + 1]]
            ]
        )
        tri = tri[
            (tri[:, 0] != tri[:, 1])
            & (tri[:, 0] != tri[:, 2])
            & (tri[:, 1] != tri[:, 2])
        ]
        used, tri = np.unique(tri, return_inverse=True)
        tri = tri.reshape(-1, 3)
        v = v[used]
        w = w[used]
        joints = joints[used]
        q = np.einsum("vnij,vj->vni", inv[joints, :, :3], v) + inv[joints, :, 3]
        q[:, :, :3] *= 0.01
        q *= w[:, :, None]
        row = np.broadcast_to(np.arange(len(v))[:, None, None], q.shape)
        col = joints[:, :, None] * 4 + np.arange(4)
        L = sparse.coo_matrix(
            (q.ravel(), (row.ravel(), col.ravel())), shape=(len(v), len(js) * 4)
        ).tocsr()
        L.eliminate_zeros()
        actual = np.asarray(me.GetPointsAttr().Get())[used]
        A = np.asarray(me.ComputeLocalToWorldTransform(0)).T
        assert (
            np.abs(
                L @ G[:, :3, :].transpose(0, 2, 1).reshape(-1, 3)
                - (actual @ A[:3, :3].T + A[:3, 3])
            ).max()
            < 0.00015
        )
        dom = names[joints[np.arange(len(w)), w.argmax(1)]]
        s = np.array(
            [0 if x.startswith("L_") else 1 if x.startswith("R_") else 2 for x in dom]
        )
        typ = np.array(
            [
                (
                    0
                    if any(
                        t in x
                        for t in ("Thumb", "Index", "Mid", "Pinky", "Ring", "_Hand")
                    )
                    else 1 if "Forearm" in x else 2
                )
                for x in dom
            ]
        )
        # Include every face touching a hand; separate distal arms from proximal body for near-camera audit.
        sides.append(
            np.full(len(tri), int("Field_Jacket" in str(p.GetPath())))
            if garments
            else np.array([np.bincount(row, minlength=3).argmax() for row in s[tri]])
        )
        kinds.append(typ[tri].min(1))
        labels.append((s, typ, dom))
        faces.append(tri + off)
        off += len(v)
        parts.append(L)
    stage = Usd.Stage.Open(m["stage"])
    table = stage.GetPrimAtPath("/World/table")
    T = np.asarray(UsdGeom.Xformable(table).ComputeLocalToWorldTransform(0)).T
    pt = triangles(table).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    top = pt[:, 2].max()
    eq = ConvexHull(pt[pt[:, 2] > top - 0.004, :2]).equations
    tab = np.ascontiguousarray(np.c_[-eq[:, :2], np.zeros(len(eq)), -eq[:, 2]])
    return (
        sparse.vstack(parts).tocsr(),
        np.concatenate(faces).astype("i4"),
        np.concatenate(sides).astype("i4"),
        np.concatenate(kinds).astype("i4"),
        tab,
        top,
        z,
        np.concatenate([s for s, t, dom in labels]),
        np.concatenate([t for s, t, dom in labels]),
        np.concatenate([dom for s, t, dom in labels]),
    )


def audit(model, g):
    L, faces, sides, kinds, tab, top, z, *_ = model
    fun = ctypes.CDLL(str(WORK / "clip.so")).check
    array = np.ctypeslib.ndpointer
    fun.argtypes = [
        array("f8", flags="C_CONTIGUOUS"),
        array("f8", flags="C_CONTIGUOUS"),
        ctypes.c_int,
        array("i4"),
        array("i4"),
        array("i4"),
        array("f8"),
        ctypes.c_int,
        ctypes.c_double,
        array("f8"),
        array("f8"),
    ]
    rows = []
    for i, G in enumerate(g):
        v = np.ascontiguousarray(L @ G[:, :3, :].transpose(0, 2, 1).reshape(-1, 3))
        T = z["T_camera_cv_from_world"][i]
        p = np.ascontiguousarray(v @ T[:3, :3].T + T[:3, 3])
        fx, fy, cx, cy = z["K_fx_fy_cx_cy"][i]
        planes = np.array(
            [
                [fx, 0, cx, 0],
                [-fx, 0, 640 - cx, 0],
                [0, fy, cy, 0],
                [0, -fy, 360 - cy, 0],
                [0, 0, 1, 0],
            ],
            dtype="d",
        )
        row = np.ones((3, 5)) * 5
        fun(v, p, len(faces), faces, sides, kinds, tab, len(tab), top, planes, row)
        rows.append(row)
    return np.array(rows)


if __name__ == "__main__":
    k = sys.argv[1]
    d = dict(np.load(REG / k / "worker.npz"))
    m = make_model(k, d)
    g = Rig(RUN).fk(d["local"], d["world_transform"])
    a = audit(m, g)
    dest = WORK / k
    dest.mkdir(exist_ok=True)
    np.save(dest / "before.npy", a)
    print(k, np.round(a.min(0) * 1000, 1), flush=True)
