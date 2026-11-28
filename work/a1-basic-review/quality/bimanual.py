"""Screen shared loads using the measured skin areas and local Coulomb contact cones."""

from contacts import *
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree
from scene_contacts import surface


def check(h, key):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    ev = {s: events(fit, s) for s in "LR"}
    if fit["kind"] == "cloth":
        return
    spans = []
    for L in ev["L"]:
        for R in ev["R"]:
            b = max(interval(L)[0], interval(R)[0])
            e = min(interval(L)[1], interval(R)[1])
            if e - b > 10 and L["object"] == R["object"]:
                spans.append((L["object"], b, e))
    if not spans:
        return
    z = np.load(dr / "worker.npz")
    shapes = object_data(key)
    models = {}
    for s in "LR":
        a = ArmSkin(h, s, z["local"], z["world_transform"], True)
        area = vertex_areas(h, a)
        mask = np.isin(a.dom, [a.js[3]] + list(a.js[4:]))
        ii = np.flatnonzero(mask & (area.cpu().numpy() > 0))
        models[s] = (a, ii, area[ii].cpu().numpy())
    records = []
    for k, b, e in spans:
        D, lo, hi, T = shapes[k]
        tri = np.load(dr / "objects" / k / "tri.npz")["tri"]
        pts, n = surface(tri, 65000)
        tree = cKDTree(pts)
        center = (tri.min((0, 1)) + tri.max((0, 1))) / 2
        scale = max(0.025, np.linalg.norm(tri.max((0, 1)) - tri.min((0, 1))) / 2)
        holds = []
        for i in range(b, e, 20):
            frames = np.arange(i, min(e, i + 20))
            R = T[frames, :3, :3].cpu().numpy()
            all_contacts = [[] for _ in frames]
            for si, s in enumerate("LR"):
                a, ix, area = models[s]
                v, _ = a.vertices(frames, coef=a.coeff[:, ix])
                local = (v - T[frames, None, :3, 3]) @ T[frames, :3, :3]
                dist = sdf(v, (D, lo, hi, T[frames])).cpu().numpy()
                v = local.cpu().numpy()
                for j in range(len(frames)):
                    sel = np.flatnonzero((dist[j] >= -0.002) & (dist[j] <= 0.003))
                    columns = []
                    if len(sel) >= 3 and area[sel].sum() >= 12:
                        near = v[j, sel]
                        samples = tree.query(near)[1]
                        grid = np.round(near / 0.011, 0).astype(int)
                        _, ix0 = np.unique(grid, axis=0, return_index=True)
                        for p, normal in zip(
                            pts[samples[ix0[:30]]], n[samples[ix0[:30]]]
                        ):
                            a0 = np.eye(3)[np.argmin(abs(normal))]
                            t1 = np.cross(a0, normal)
                            t1 /= max(1e-9, np.linalg.norm(t1))
                            t2 = np.cross(normal, t1)
                            for tan in [t1, -t1, t2, -t2]:
                                f = -normal + 0.55 * tan
                                columns.append(
                                    np.r_[
                                        f,
                                        np.cross(p - center, f) / scale,
                                        si == 0,
                                        si == 1,
                                    ]
                                )
                    all_contacts[j].append(columns)
            for j, (left, right) in enumerate(all_contacts):
                ok = False
                if left and right:
                    A = np.array(left + right).T
                    desired = R[j].T @ np.array([0.0, 0.0, 1.0])
                    # Gravity-normalized wrench and a small required load share from each hand.
                    A[6:] *= 0.02
                    target = np.r_[desired, 0, 0, 0, 0.012, 0.012]
                    fitw = lsq_linear(
                        A, target, bounds=(0, 2.0), method="bvls", tol=1e-6, max_iter=45
                    ).x
                    ok = (
                        np.linalg.norm((A @ fitw - target)[:6]) < 0.13
                        and min((A @ fitw)[6:]) > 0.002
                    )
                holds.append(ok)
        records.append(
            dict(
                object=k,
                begin=b,
                end=e,
                friction=0.55,
                static_wrench_fraction=round(float(np.mean(holds)), 4),
            )
        )
    write(
        dr / "bimanual-support.json",
        dict(
            passed=all(x["static_wrench_fraction"] >= 0.95 for x in records),
            worker_sha256=hashlib.sha256((dr / "worker.npz").read_bytes()).hexdigest(),
            holds=records,
        ),
    )


if __name__ == "__main__":
    h = Human()
    for row in read(LAYOUT / "tasks.json"):
        check(h, row["key"])
