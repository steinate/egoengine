"""Test the calibrated optical centre against complete native garments, including their unseen surfaces."""

from surface import *


def inspect(k):
    dr = WORK / k
    d = dict(np.load(dr / "worker.npz"))
    model = make_model(k, d, garments=True)
    L, faces, group, *_ = model
    h = Rig(RUN)
    g = h.fk(d["local"], d["world_transform"])
    z = model[6]
    eye = z["T_world_from_camera_cv"][:, :3, 3]
    out = []
    for i, G in enumerate(g):
        p = L @ G[:, :3, :].transpose(0, 2, 1).reshape(-1, 3) - eye[i]
        a, b, c = np.moveaxis(p[faces], 1, 0)
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        dot = lambda u, v: np.einsum("ij,ij->i", u, v)
        num = dot(a, np.cross(b, c))
        den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        angles = 2 * np.arctan2(num, den)
        winds = [abs(angles[group == j].sum()) / (4 * np.pi) for j in (0, 1)]
        # Exact point-to-triangle distance. Only triangles whose AABB is nearer than a vertex need consideration.
        nearest = np.linalg.norm(p, axis=1).min()
        bb = np.maximum(
            0,
            np.maximum(
                np.minimum(np.minimum(a, b), c), -np.maximum(np.maximum(a, b), c)
            ),
        )
        near = dot(bb, bb) <= nearest**2 + 1e-9
        aa, bb, cc = a[near], b[near], c[near]
        n = np.cross(bb - aa, cc - aa)
        nn = dot(n, n).clip(1e-25)
        foot = n * (dot(aa, n) / nn)[:, None]
        inside = (
            (dot(np.cross(bb - aa, foot - aa), n) >= 0)
            & (dot(np.cross(cc - bb, foot - bb), n) >= 0)
            & (dot(np.cross(aa - cc, foot - cc), n) >= 0)
            & (nn > 1e-22)
        )
        nearest = min(nearest, np.linalg.norm(foot[inside], axis=1).min(initial=5))
        for u, v in ((aa, bb), (bb, cc), (cc, aa)):
            e = v - u
            t = (-dot(u, e) / dot(e, e).clip(1e-25)).clip(0, 1)
            nearest = min(
                nearest, np.linalg.norm(u + t[:, None] * e, axis=1).min(initial=5)
            )
        out.append([*winds, nearest])
    a = np.array(out)
    np.savez_compressed(dr / "garment-by-frame.npz", rows=a)
    q = dict(
        max_abs_winding_per_garment=a[:, :2].max(0).tolist(),
        min_optical_centre_distance_mm=float(a[:, 2].min() * 1000),
        frames_inside_either_garment=int((a[:, :2].max(1) > 0.5).sum()),
        frames=len(a),
    )
    write(dr / "garment-camera.json", q)
    print(k, q, flush=True)


if __name__ == "__main__":
    inspect(sys.argv[1])
