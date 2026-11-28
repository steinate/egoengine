"""Measure the skin inside the imaged handle and its detached mounts, including the actual curved bar cross-section."""

from common import *
from contact import skin_points
from scipy.ndimage import distance_transform_edt, map_coordinates
import open3d as o


def make(k):
    profile = ROOT / "profiles" / k
    tri = np.load(profile / "model.npz")["tri"]
    W, t, H = read(profile / "patch.json")["mesh_size"]
    v, ii = np.unique(tri.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    mesh = o.geometry.TriangleMesh(
        o.utility.Vector3dVector(v), o.utility.Vector3iVector(ii.reshape(-1, 3))
    )
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    idx, _, _ = mesh.cluster_connected_triangles()
    idx = np.asarray(idx)
    parts = []
    for i in np.unique(idx):
        part = o.geometry.TriangleMesh(mesh)
        part.remove_triangles_by_mask(idx != i)
        part.remove_unreferenced_vertices()
        low, hi = part.get_min_bound(), part.get_max_bound()
        if low[0] > 0.70 * W and hi[1] > 0.52 * t and hi[2] - low[2] > 0.004:
            parts.append(part)
    assert parts
    low = np.stack([v.get_min_bound() for v in parts]).min(0) - 0.002
    high = np.stack([v.get_max_bound() for v in parts]).max(0) + 0.002
    step = 0.0005
    a = [np.arange(l, u + step, step) for l, u in zip(low, high)]
    x, z = np.meshgrid(a[0], a[2], indexing="ij")
    y = 0 * x
    mask = np.zeros((len(a[0]), len(a[1]), len(a[2])), bool)
    for part in parts:
        scene = o.t.geometry.RaycastingScene(nthreads=1)
        scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(part))

        def face(start, sign):
            rays = np.stack([x, y + start, z, y, y + sign, y], -1).astype("f")
            return (
                start
                + sign
                * scene.cast_rays(o.core.Tensor(rays), nthreads=1)["t_hit"].numpy()
            )

        lo, hi = face(-1, 1), face(1, -1)
        mask |= (a[1][None, :, None] >= lo[:, None, :]) & (
            a[1][None, :, None] <= hi[:, None, :]
        )
    dist = np.maximum(distance_transform_edt(mask) * step - step / 2, 0).astype("f")
    np.savez_compressed(profile / "handle-shell.npz", origin=low, step=step, depth=dist)


def check(k, tag):
    f = ROOT / "profiles" / k
    grid = f / "handle-shell.npz"
    if not grid.exists():
        make(k)
    h = Rig(RUN)
    T = np.linalg.inv(np.load(f / "model.npz")["T"])
    d = np.load(
        REG / k / "worker.npz"
        if tag == "before"
        else ROOT / "trials" / tag / k / "worker.npz"
    )
    gs = h.fk(d["local"], d["world_transform"])
    s = read(f / "patch.json")["side"]
    z = np.load(grid)
    depth = []
    for ix in np.array_split(np.arange(len(gs)), max(1, len(gs) // 15)):
        p = (
            skin_points(RUN, s, gs[ix], slice(None)) @ T[ix, :3, :3].transpose(0, 2, 1)
            + T[ix, None, :3, 3]
        )
        val = map_coordinates(
            z["depth"],
            ((p - z["origin"]) / z["step"]).transpose(2, 0, 1),
            order=1,
            mode="constant",
            cval=0.0,
        )
        depth.extend(val.max(1))
    out = ROOT / "audit" / k
    np.savez_compressed(out / (tag + "-handle-shell.npz"), depth_m=depth)
    print(
        k,
        tag,
        round(max(depth) * 1000, 2),
        int(np.argmax(depth)),
        int((np.array(depth) > 0.003).sum()),
    )


if __name__ == "__main__":
    k = sys.argv[1]
    for tag in sys.argv[2:]:
        check(k, tag)
