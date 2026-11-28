"""Check contact with the same material patch on opposite sides of a deforming cloth surface."""

from fit import *
from scipy.spatial import cKDTree
from pxr import Usd, UsdGeom


def run(h, key):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    z = np.load(dr / "worker.npz")
    st = Usd.Stage.Open(fit["source"])
    m = UsdGeom.Mesh(st.GetPrimAtPath("/root/model/triangles"))
    face = np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    edges = np.sort(
        np.concatenate([face[:, [0, 1]], face[:, [1, 2]], face[:, [0, 2]]]), axis=1
    )
    unique, count = np.unique(edges, axis=0, return_counts=True)
    boundary = np.unique(unique[count == 1])
    pts = np.array(
        [np.asarray(m.GetPointsAttr().Get(int(i + 1))) for i in range(len(z["local"]))]
    )
    report = {}
    fixed = fit["table_corners"][0][2]
    for side in "LR":
        a = ArmSkin(h, side, z["local"], z["world_transform"], True)
        ids = np.where(
            np.isin(
                a.dom,
                [
                    h.idx(side + "_" + f + str(j))
                    for f in ("Thumb", "Index")
                    for j in (2, 3)
                ],
            )
        )[0]
        thumb = np.isin(a.dom[ids], [h.idx(side + "_Thumb2"), h.idx(side + "_Thumb3")])
        near = []
        opening = []
        for ix in range(9):
            v, _ = a.vertices(slice(ix, ix + 1))
            tree = cKDTree(pts[ix])
            opening.append(float(tree.query(v[0].cpu().numpy())[0].min() * 1000))
        for ev in events(fit, side):
            b, e = interval(ev)
            vid = ev["vertex"]
            f = face[np.any(face == vid, axis=1)]
            c = pts[b:e, vid]
            tr = pts[b:e, f]
            normal = np.cross(tr[:, :, 1] - tr[:, :, 0], tr[:, :, 2] - tr[:, :, 0]).sum(
                1
            )
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
            values = []
            worst = []
            for start in range(b, e, 60):
                stop = min(e, start + 60)
                v, _ = a.vertices(slice(start, stop), coef=a.coeff[:, ids])
                delta = v.cpu().numpy() - c[start - b : stop - b, None]
                d = np.linalg.norm(delta, axis=2)
                height = np.einsum("fvi,fi->fv", delta, normal[start - b : stop - b])
                close = d < 0.009
                # At least three distinct samples of each distal pad on opposite sides of the material point.
                bins = [
                    [
                        (
                            close[:, group]
                            & (height[:, group] * sgn > 0.0001)
                            & (height[:, group] * sgn < 0.0035)
                        ).sum(1)
                        >= 3
                        for sgn in [-1, 1]
                    ]
                    for group in (thumb, ~thumb)
                ]
                values.extend((bins[0][0] & bins[1][1]) | (bins[0][1] & bins[1][0]))
                worst.extend(np.maximum(d[:, thumb].min(1), d[:, ~thumb].min(1)))
            near.append(
                dict(
                    begin=b,
                    end=e,
                    vertex=int(vid),
                    start_table_clearance_mm=round(
                        float((pts[b, vid, 2] - fixed) * 1000), 2
                    ),
                    nearest_free_edge_at_onset_mm=(
                        round(
                            float(
                                np.min(
                                    np.linalg.norm(
                                        pts[b, boundary] - pts[b, vid], axis=1
                                    )
                                )
                                * 1000
                            ),
                            2,
                        )
                        if len(boundary)
                        else None
                    ),
                    opposed_material_fraction=round(float(np.mean(values)), 4),
                    p95_patch_distance_mm=round(
                        float(np.percentile(worst, 95) * 1000), 2
                    ),
                )
            )
        report[side] = dict(
            opening_vertex_distance_mm=round(min(opening), 2), holds=near
        )
    write(dr / "cloth-contact.json", report)
    print(key, report, flush=True)


if __name__ == "__main__":
    h = Human()
    for k in ["fold_short_shirts", "fold_short_pants", "fold_towels"]:
        run(h, k)
