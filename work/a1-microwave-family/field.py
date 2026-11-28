"""Depth interval of the door panel, queried on the original moving mesh in metric coordinates."""

from common import *
import open3d as o3
from scipy.ndimage import distance_transform_edt, map_coordinates


def build(k):
    dr = ROOT / "profiles" / k
    model = np.load(dr / "model.npz")
    p = read(dr / "patch.json")
    tri = model["tri"]
    w, t, h = p["mesh_size"]
    if p["kind"] == "handle":
        tri = tri[tri[:, :, 1].mean(1) < t * 0.53]
    scene = o3.t.geometry.RaycastingScene(nthreads=1)
    v = tri.reshape(-1, 3).astype("f")
    ii = np.arange(len(v), dtype="uint32").reshape(-1, 3)
    scene.add_triangles(v, ii)
    x, z = np.meshgrid(np.linspace(0, w, 128), np.linspace(0, h, 96), indexing="ij")
    y = x * 0

    def hit(start, sign):
        rays = np.stack([x, y + start, z, y, y + sign, y], -1).astype("f")
        return (
            start
            + sign * scene.cast_rays(o3.core.Tensor(rays), nthreads=1)["t_hit"].numpy()
        )

    low = hit(-1, 1)
    high = hit(1, -1)
    ok = np.isfinite(low) & np.isfinite(high)
    nearest = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    low = low[tuple(nearest)]
    high = high[tuple(nearest)]
    np.savez_compressed(dr / "panel.npz", low=low, high=high, size=[w, t, h], valid=ok)


class Panel:
    def __init__(self, dr):
        data = np.load(dr / "panel.npz")
        self.size = data["size"]
        self.low = data["low"]
        self.high = data["high"]

    def depth(self, pts):
        w, t, h = self.size
        a, b = self.low.shape
        x, y, z = pts.reshape(-1, 3).T
        uv = np.stack([x * (a - 1) / w, z * (b - 1) / h])
        lo, hi = [
            map_coordinates(grid, uv, order=1, mode="nearest")
            for grid in (self.low, self.high)
        ]
        dep = np.minimum.reduce([y - lo, hi - y, x, w - x, z, h - z])
        return dep.reshape(pts.shape[:-1])


if __name__ == "__main__":
    for k in keys():
        build(k)
