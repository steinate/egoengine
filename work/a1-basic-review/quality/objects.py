"""Store scene triangles in metric object coordinates and rigid transforms at source frame rate."""

from quality import *
from pxr import Usd, UsdGeom
import open3d as o3d
import re
from scipy.spatial import cKDTree


def rigid(mat):
    scales = np.linalg.norm(mat[:, :3, :3], axis=1)
    a = mat.copy()
    a[:, :3, :3] /= scales[:, None, :]
    if not np.allclose(
        a[:, :3, :3].transpose(0, 2, 1) @ a[:, :3, :3], np.eye(3), atol=0.001
    ):
        raise ValueError("non-rigid object basis")
    return a


def mesh_scene(tri):
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(tri.reshape(-1, 3).astype("f4"))
    mesh.triangle.indices = o3d.core.Tensor(
        np.arange(tri.shape[0] * 3, dtype="i4").reshape(-1, 3)
    )
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(mesh)
    return scene


def triangles(root):
    chunks = []
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or "collis" in str(p.GetPath()).lower():
            continue
        mesh = UsdGeom.Mesh(p)
        if mesh.ComputeVisibility(0) == "invisible":
            continue
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        if not len(counts):
            continue
        starts = np.cumsum(np.r_[0, counts[:-1]])
        ii = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        v = np.array(mesh.GetPointsAttr().Get(0))
        xf = np.asarray(mesh.ComputeLocalToWorldTransform(0)).T
        v = v @ xf[:3, :3].T + xf[:3, 3]
        for k in range(1, counts.max() - 1):
            i = starts[counts > k + 1]
            chunks.append(v[np.stack([ii[i], ii[i + k], ii[i + k + 1]], 1)])
    if not chunks:
        raise ValueError(str(root.GetPath()) + " empty")
    return np.concatenate(chunks)


def shape(dr, tri, mats):
    dr.mkdir(exist_ok=True, parents=True)
    t = rigid(mats)
    tri = (tri - t[0, :3, 3]) @ t[0, :3, :3]
    tri = tri[
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        > 1e-12
    ]
    scene = mesh_scene(tri)
    lo = tri.min((0, 1)) - 0.025
    hi = tri.max((0, 1)) + 0.025
    spacing = max(0.0025, max(hi - lo) / 110)
    axes = [
        np.linspace(a, b, max(7, int(np.ceil((b - a) / spacing)) + 1), dtype=np.float32)
        for a, b in zip(lo, hi)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    sd = np.concatenate(
        [
            scene.compute_signed_distance(
                o3d.core.Tensor(np.ascontiguousarray(q)), nthreads=4, nsamples=3
            ).numpy()
            for q in np.array_split(grid, 8)
        ]
    )
    np.savez_compressed(
        dr / "field.npz", lo=lo, hi=hi, dist=sd.transpose(2, 1, 0).astype("f2"), T=t
    )
    np.savez_compressed(dr / "tri.npz", tri=tri.astype("f4"))


def build(key):
    fit = read(LAYOUT / key / "fit.json")
    if fit["kind"] == "cloth":
        return
    dr = HERE / key / "objects"
    dr.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(LAYOUT / key / "scene.usda"))
    with np.load(LAYOUT / key / "motion.npz") as mo:
        for k, a in fit["paths"].items():
            path = a.split(".")[0]
            if (
                path.startswith(("/World/Robot", "/World/Head"))
                or k == "0" * 32
                or "defaultgroundplane" in path.lower()
            ):
                continue
            p = stage.GetPrimAtPath(path)
            name = k if fit["kind"] == "rigid" else path.split("/")[2]
            out = dr / name
            if (out / "tri.npz").exists():
                continue
            xf = UsdGeom.Xformable(p)
            m = mo[k]
            # Animated xform is one of potentially several authored xform ops.
            ops = xf.GetOrderedXformOps()
            where = [i for i, op in enumerate(ops) if str(op.GetAttr().GetPath()) == a][
                0
            ]
            l = (
                np.eye(4)
                if xf.GetResetXformStack()
                else np.asarray(
                    UsdGeom.Xformable(p.GetParent()).ComputeLocalToWorldTransform(0)
                ).T
            )
            rr = np.eye(4)
            for op in ops[:where]:
                l = l @ np.asarray(op.GetOpTransform(0)).T
            for op in ops[where + 1 :]:
                rr = rr @ np.asarray(op.GetOpTransform(0)).T
            mats = l @ m @ rr
            assert np.allclose(
                mats[0], np.asarray(xf.ComputeLocalToWorldTransform(0)).T, atol=1e-4
            ), name
            shape(out, triangles(p), mats)
    print(key, flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:] or [r["key"] for r in read(LAYOUT / "tasks.json")]:
        try:
            build(k)
        except Exception as e:
            import traceback

            traceback.print_exc()
