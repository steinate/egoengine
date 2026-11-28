"""Independent screening on dense Worker skin; unknown or failed tests block release."""

from fit import object_data, events, interval
from quality import *
from solve_hoi import sdf
from pxr import Usd, UsdGeom, UsdSkel
from scipy.spatial import cKDTree
import hashlib


def vertex_areas(h, a):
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
    query = cache.GetSkinningQuery(mesh.GetPrim())
    bind = np.array(query.GetGeomBindTransform()).T
    v = (np.asarray(mesh.GetPointsAttr().Get()) @ bind[:3, :3].T + bind[:3, 3]) * 0.01
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    start = np.cumsum(np.r_[0, counts[:-1]])
    areas = np.zeros(len(v))
    for k in range(1, counts.max() - 1):
        i = start[counts > k + 1]
        tri = np.stack([idx[i], idx[i + k], idx[i + k + 1]], 1)
        t = v[tri]
        area = (
            np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 6
        )
        for col in tri.T:
            np.add.at(areas, col, area)
    m = np.asarray(sk.GetBindTransformsAttr().Get()).transpose(0, 2, 1).copy()
    m[:, :3, 3] *= 0.01
    s = a.skin
    mat = m[s["ids"][: a.count]]
    points = (mat[:, :, :3, :3] @ s["offset"][: a.count, :, :, None]).squeeze(-1) + mat[
        :, :, :3, 3
    ]
    p = (points * s["weight"][: a.count, :, None]).sum(1)
    gap, ii = cKDTree(v).query(p)
    if gap.max() > 0.00005:
        raise ValueError(("native vertex identity", gap.max()))
    areas_kept = np.zeros(len(a.dom))
    _, visible = np.unique(ii, return_index=True)
    areas_kept[visible] = areas[ii[visible]] * 1e6
    return tensor(areas_kept)


def verify(h, key):
    from batch import has_geometry

    dr = HERE / key
    z = np.load(dr / "worker.npz")
    l, w = z["local"], z["world_transform"]
    fit = read(LAYOUT / key / "fit.json")
    shapes = object_data(key)
    source = np.load(LAYOUT / key / "worker.npz")
    out = {
        "geometry_complete": has_geometry(key),
        "source_invariants": all(
            np.array_equal(z[k], source[k])
            for k in ("ego", "time", "source_frame", "world_transform")
        ),
    }
    for side in "LR":
        a = ArmSkin(h, side, l, w)
        areas = vertex_areas(h, a)
        ev = events(fit, side)
        dist_min = {}
        records = []
        R = l[:, a.js, :3, :3]
        rr = (
            Rotation.from_matrix(
                (R[:-1].transpose(0, 1, 3, 2) @ R[1:]).reshape(-1, 3, 3)
            )
            .as_rotvec()
            .reshape(len(R) - 1, len(a.js), 3)
        )
        ang = np.linalg.norm(rr, axis=2) * 180 / np.pi
        acc = np.linalg.norm(np.diff(rr, axis=0), axis=-1) * 180 / np.pi
        for k, (field, lo, hi, T) in shapes.items():
            near_frames = []
            m = 1.0
            first = 1.0
            relevant = [x for x in ev if x.get("object") == k]
            tables = {interval(x): [] for x in relevant}
            for i in range(0, len(l), 24):
                sl = slice(i, i + 24)
                v, _ = a.vertices(sl)
                shape = (field, lo, hi, T[sl])
                d = sdf(v, shape)
                mm = d.min(1).values
                m = min(m, float(mm.min()))
                if i == 0:
                    first = float(mm[:9].min())
                mask = d < 0.003
                for (b, e), rows in tables.items():
                    ix = np.arange(max(i, b), min(i + len(v), e)) - i
                    if len(ix) == 0:
                        continue
                    # Measure true skin area represented by those vertices; positive and negative near-surfaces only.
                    patch = (mask & (d >= -0.002)) * areas
                    thumb = np.isin(
                        a.dom, [h.idx(side + "_Thumb" + str(n)) for n in [2, 3]]
                    )
                    fingers = np.isin(
                        a.dom,
                        [
                            h.idx(side + "_" + f + str(n))
                            for f in h.fingers[1:]
                            for n in [2, 3]
                        ],
                    )
                    axis = []
                    has = []
                    for group in (thumb, fingers):
                        ar = patch[:, group]
                        area = ar.sum(-1)
                        center = (ar[..., None] * v[:, group]).sum(1) / area[
                            :, None
                        ].clamp(min=1e-8)
                        axis.append(center)
                        has.append((area >= 12) & ((ar > 0).sum(1) >= 3))
                    norms = []
                    for pt in axis:
                        normal = []
                        for offset in torch.eye(3, device="cuda") * 0.001:
                            normal.append(
                                (
                                    sdf(pt[:, None] + offset, shape)
                                    - sdf(pt[:, None] - offset, shape)
                                )[:, 0]
                            )
                        norms.append(
                            torch.nn.functional.normalize(torch.stack(normal, 1), dim=1)
                        )
                    valid = has[0] & has[1] & ((norms[0] * norms[1]).sum(1) < -0.4)
                    rows.extend(valid[ix].cpu().tolist())
            dist_min[k] = dict(
                opening_mm=round(first * 1000, 2), min_mm=round(m * 1000, 2)
            )
            for (b, e), rows in tables.items():
                records.append(
                    dict(
                        object=k,
                        begin=b,
                        end=e,
                        bilateral_patch_fraction=round(float(np.mean(rows)), 4),
                    )
                )
        out[side] = {
            "objects": dist_min,
            "holds": records,
            "max_joint_step_deg": round(float(ang.max()), 2),
            "max_joint_step_change_deg": round(float(acc.max()), 2),
            "p99_joint_step_deg": round(float(np.percentile(ang, 99)), 2),
        }
    write(dr / "contacts.json", out)
    return out


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:]:
        r = verify(h, k)
        print(k, [(s, r[s]["holds"]) for s in "LR"], flush=True)
