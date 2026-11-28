"""Measure native object/table separation at the recorded starting pose."""

from objects import *


def inspect(k):
    dr = HERE / k
    fit = read(LAYOUT / k / "fit.json")
    stage = Usd.Stage.Open(str(LAYOUT / k / "scene.usda"))
    t = stage.GetPrimAtPath("/World/table")
    if not t:
        return
    scene = mesh_scene(triangles(t))
    res = {}
    for shape in (dr / "objects").glob("*/tri.npz"):
        z = np.load(shape.parent / "field.npz")
        T = z["T"]
        v = np.load(shape)["tri"].reshape(-1, 3)
        v = np.unique(v, axis=0)
        p = v @ T[0, :3, :3].T + T[0, :3, 3]
        height = fit["table_corners"][0][2]
        # Evaluate the visible supporting mesh underneath the object's lower surface.
        v0 = p
        orig = v0.copy()
        orig[:, 2] = max(p[:, 2].max(), height) + 0.02
        rays = np.c_[orig, np.tile([0.0, 0.0, -1.0], (len(orig), 1))]
        hit = scene.cast_rays(
            o3d.core.Tensor(np.ascontiguousarray(rays, dtype="f4")), nthreads=3
        )
        dist = hit["t_hit"].numpy()
        valid = np.isfinite(dist)
        if not valid.any():
            continue
        gap = v0[valid, 2] - (orig[valid, 2] - dist[valid])
        motion = np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1)
        onset = np.where(motion > 0.001)[0]
        res[shape.parent.name] = dict(
            native_vertical_gap_mm=round(float(gap.min() * 1000), 2),
            first_frame_origin_moves_1mm=int(onset[0]) if len(onset) else None,
            table_hit_vertices=int(valid.sum()),
        )
    write(dr / "source-support.json", res)
    print(k, res)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        inspect(k)
