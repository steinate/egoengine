"""Metric link geometry, friction-cone diagnostics and action-specific contact proposals."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from mechanism import root_series, mo, matrix, tp
from track import loadcache
from pxr import Usd, UsdGeom

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
SOURCE = RUN / "a1-articulation"
MODES = {
    "close_the_electriccooker": "press",
    "close_the_laptop": "press",
    "close_the_pot": "press",
    "close_the_trashcan": "press",
    "close_the_microwave_left_arm": "push",
    "open_the_laptop": "rim",
    "open_the_pot": "lift",
    "open_the_trashcan": "lift",
    "open_the_microwave_right_arm_part1": "handle",
    "pull_the_storagefurniture_left_arm_bottom": "hook",
    "push_the_storagefurniture_right_arm_top": "push",
    "rotate_the_left_hearth_right_arm_clockwise": "turn",
    "open_the_microwave_from_scratch": "handle",
    "heat_the_food_in_the_microwave": "push",
    "close_the_package": "fold",
}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def inputs(key):
    alt = key == "close_the_laptop"
    return (
        (HERE / "inputs" if alt else SOURCE) / key,
        (HERE if alt else RUN) / "a1-five-replays" / ("art_" + key),
    )


def surface(tri, n, seed=14):
    faces = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(faces, axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tri), n, p=area / area.sum())
    uv = rng.random((n, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    t = tri[idx]
    return t[:, 0] + (t[:, 1] - t[:, 0]) * uv[:, :1] + (t[:, 2] - t[:, 0]) * uv[
        :, 1:
    ], unit(faces[idx])


def rigid_food(d, data):
    st = Usd.Stage.Open(json.load(open(d / "food.json"))["asset"])
    aligned = next(p for p in st.Traverse() if p.GetName() == "Aligned")
    tris = []
    for p in Usd.PrimRange(aligned, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or "colli" in str(p.GetPath()).lower():
            continue
        m = UsdGeom.Mesh(p)
        v = tp(
            np.linalg.inv(matrix(aligned)) @ matrix(p),
            np.asarray(m.GetPointsAttr().Get()),
        )
        counts = np.array(m.GetFaceVertexCountsAttr().Get())
        ids = np.array(m.GetFaceVertexIndicesAttr().Get())
        starts = np.cumsum(np.r_[0, counts[:-1]])
        for j in range(1, max(counts) - 1):
            i = starts[counts > j + 1]
            tris.append(v[np.stack([ids[i], ids[i + j], ids[i + j + 1]], 1)])
    mat = np.repeat(np.eye(4)[None], len(data["frame_index"]), axis=0)
    mat[:, :3, 3] = data["pick_0/translation"]
    mat[:, :3, :3] = Rotation.from_quat(
        data["pick_0/orientation"][:, [1, 2, 3, 0]]
    ).as_matrix()
    return np.concatenate(tris) * data["pick_0/scale"][0], mat


def geometry(key):
    d, ep = inputs(key)
    raw = np.load(d / "trajectory.npz")
    root = root_series(raw, key)
    parts = {}
    mask = None
    for index in range(2 if key == "close_the_package" else 1):
        suff = "-second" if index else ""
        info = json.loads((d / ("tracking" + suff + ".json")).read_text())
        m = loadcache(info["cache"])
        q = np.load(d / ("q-tracked" + suff + ".npy"))
        scale = m["scale"]
        tri = m["v"][m["t"]] * scale
        sel = m["g"][m["t"][:, 0]]
        mask = sel.copy() if mask is None else mask | sel
        move = np.array([mo(m, a) for a in q])
        move[:, :3, 3] *= scale
        parts["link" + str(index)] = (tri[sel], root @ move)
    parts["housing"] = (tri[~mask], root)
    if key == "heat_the_food_in_the_microwave":
        parts["food"] = rigid_food(d, raw)
    st = Usd.Stage.Open(str(ep / "replay.usdc"))
    table = st.GetPrimAtPath("/World/Table")
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode(0), ["default", "render", "proxy"])
        .ComputeWorldBound(table)
        .ComputeAlignedRange()
    )
    return parts, float(bounds.GetMax()[2]), raw


def field(tri, cache):
    if cache.exists():
        z = np.load(cache)
        return z["field"], z["low"], z["high"]
    import open3d as o

    tri = tri[
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        > 1e-13
    ]
    low = tri.min((0, 1)) - 0.055
    high = tri.max((0, 1)) + 0.055
    shape = np.clip(np.ceil((high - low) / 0.0035).astype(int) + 1, 12, 144)
    scene = o.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(
        np.ascontiguousarray(tri.reshape(-1, 3), "f"),
        np.arange(tri.size // 3, dtype="uint32").reshape(-1, 3),
    )
    x, y, z = [np.linspace(a, b, n, dtype="f") for a, b, n in zip(low, high, shape)]
    out = []
    for zz in np.array_split(z, max(1, len(z) // 6)):
        pts = np.stack(np.meshgrid(zz, y, x, indexing="ij"), -1)[..., [2, 1, 0]].copy()
        dist = scene.compute_distance(o.core.Tensor(pts), nthreads=2).numpy()
        out.append(dist)
    unsigned = np.concatenate(out)
    # Triangle soups include duplicate faces and open CAD sheets. Ray parity can
    # label air behind a 20-mm door as 95 mm inside it. Flood only bounded voids.
    from scipy.ndimage import binary_fill_holes

    band = 0.55 * np.linalg.norm((high - low) / (shape - 1))
    shell = unsigned <= band
    interior = binary_fill_holes(shell) & ~shell
    values = np.where(interior, -unsigned, unsigned - band).astype(np.float32)
    np.savez_compressed(cache, field=values, low=low, high=high)
    return values, low, high


def cone_residual(points, normals, force, torque, center):
    # Unit load with a 5-cm moment arm convention, eight friction rays per patch.
    vs = []
    for pt, n in zip(points, normals):
        tangent = unit(np.cross(n, [1, 0, 0] if abs(n[0]) < 0.8 else [0, 1, 0]))
        for a in np.arange(8) * np.pi / 4:
            f = -n + 0.6 * (np.cos(a) * tangent + np.sin(a) * np.cross(n, tangent))
            vs.append(np.r_[f, np.cross(pt - center, f) / 0.05])
    y = np.r_[force, torque]
    y = unit(y)
    from scipy.optimize import lsq_linear

    fit = lsq_linear(np.array(vs).T, y, bounds=(0, 10))
    return float(np.linalg.norm(np.array(vs).T @ fit.x - y))


def candidate(tri, mat, anchor, mode, b, e):
    ref = (b + e - 1) // 2
    M = mat[ref]
    center = tp(np.linalg.inv(M), anchor[ref])
    pts, norm = surface(tri, 32000)
    eye = unit(np.array([0.0, -0.85, 0.52]) @ M[:3, :3])
    up = np.array([0.0, 0.0, 1.0]) @ M[:3, :3]
    drift = (anchor[min(e - 1, ref + 5)] - anchor[max(b, ref - 5)]) @ M[:3, :3]
    moving = unit(drift) if np.linalg.norm(drift) > 0.0003 else -eye
    pref = unit(eye * 0.35 + up * 0.9) if mode in ("press", "fold") else eye
    if mode == "push":
        pref = unit(0.65 * eye - 0.55 * moving)
    dist = np.linalg.norm(pts - center, axis=1)
    if mode in ("press", "push", "fold"):
        sel = np.argmin(
            dist / 0.035
            + 0.95 * (1 - norm @ pref)
            + 0.45 * np.maximum(norm @ moving, 0)
        )
        n = norm[sel].copy()
        if n @ pref < 0:
            n = -n
        return pts[sel], n, None, None
    # Restrict pairs to the contact neighborhood of the demonstrated affordance.
    ix = np.argsort(dist)[: max(350, min(6000, np.count_nonzero(dist < 0.060)))]
    ids = ix[np.linspace(0, len(ix) - 1, min(360, len(ix)), dtype=int)]
    p = pts[ids]
    n = norm[ids]
    diff = p[:, None] - p[None, :]
    w = np.linalg.norm(diff, axis=-1)
    direc = unit(diff)
    a = np.sum(direc * n[:, None], axis=-1)
    z = -np.sum(direc * n[None, :], axis=-1)
    width = 0.032 if mode in ("turn", "food", "lift") else 0.022
    mid = 0.5 * (p[:, None] + p[None, :])
    cen = np.linalg.norm(mid - center, axis=-1)
    score = (
        cen / 0.035 + abs(w - width) / 0.045 + 1.9 * (2 - a - z) + 0.5 * (1 + n @ n.T)
    )
    score += np.where((w >= 0.006) & (w < 0.082), 0, 100.0)
    if mode in ("hook", "handle"):
        score -= 0.38 * np.abs(direc @ eye)
    elif mode == "food":
        major = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
        score += 0.7 * abs(direc @ major)
    i, j = np.unravel_index(np.argmin(score), score.shape)
    return p[i], n[i], p[j], n[j]
