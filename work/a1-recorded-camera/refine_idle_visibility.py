from pathlib import Path
import numpy as np, sys, json
from pxr import Usd, UsdGeom
import open3d as o
import argparse

parser = argparse.ArgumentParser(
    description="Refine the resting arm pose using near-camera Worker mesh intersections."
)
parser.add_argument("run", type=Path)
parser.add_argument(
    "output", type=Path, help="Directory containing the first-stage worker.npz"
)
args = parser.parse_args()
r = args.run
out = args.output
k = "watering_plants_left_arm"
sys.path[:0] = [str(r / "a1-hoi-quality"), str(r / "a1-recorded-camera")]
from quality import Human, ArmSkin, tensor, project_params, table_distance
import importlib.util

spec = importlib.util.spec_from_file_location(
    "render_skin", r / "a1-recorded-camera/worker_skin.py"
)
skin_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skin_module)
bind_worker = skin_module.bind_worker
p = r / "a1-recorded-camera/tasks" / k
m = json.loads((p / "input.json").read_text())
fit = json.loads((Path(m["layout"]) / "fit.json").read_text())
d = dict(np.load(out / "worker.npz"))
h = Human()
a = ArmSkin(h, "R", d["local"], d["world_transform"], True)
z = np.load(p / "extrinsics.npz")
T = z["T_world_from_camera_cv"][0]
fx, fy, cx, cy = z["K_fx_fy_cx_cy"][0]
ref = a.params()[0].cpu().numpy()
rng = np.random.default_rng(381)
N = 480
qs = np.tile(ref, (N, 1))
qs[1:, :9] += rng.normal(size=(N - 1, 9)) * [
    0.30,
    0.35,
    0.65,
    0.65,
    0.65,
    0.55,
    0.18,
    0.16,
    0.18,
]
qs = project_params(tensor(qs))
ii = np.zeros(N, dtype=int)
v, g = a.vertices(ii, q=qs)
gap = table_distance(v, fit).amin(1).cpu().numpy()
el = g[:, a.ids[a.js[2]], :3, 3].cpu().numpy()
wr = g[:, a.ids[a.js[3]], :3, 3].cpu().numpy()
sh = g[:, a.ids[a.js[1]], :3, 3].cpu().numpy()
eligible = (
    (gap > 0.009)
    & (el[:, 0] > sh[:, 0] - 0.01)
    & (wr[:, 2] < sh[:, 2] - 0.2)
    & (wr[:, 1] < T[1, 3] + 0.1)
)
choices = np.flatnonzero(eligible)
choices = choices[
    np.argsort(np.linalg.norm(qs.cpu().numpy()[choices, :9] - ref[:9], axis=1))
]
choices = choices[:160]
rot = a.rotations(qs).cpu().numpy()
batch = np.broadcast_to(d["local"][0], (len(choices), *d["local"].shape[1:])).copy()
batch[:, a.js[:4], :3, :3] = rot[choices, :4]
st = Usd.Stage.CreateInMemory()
pose = bind_worker(r, st, {**d, "local": batch})
xfs = []
for prim in st.Traverse():
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == "invisible":
            continue
        ct = np.array(mesh.GetFaceVertexCountsAttr().Get())
        ix = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        start = np.cumsum(np.r_[0, ct[:-1]])
        tr = np.concatenate(
            [
                np.stack([ix[b], ix[b + j], ix[b + j + 1]], 1)
                for j in range(1, ct.max() - 1)
                for b in [start[ct > j + 1]]
            ]
        )
        tr = tr[(tr[:, 0] != tr[:, 1]) & (tr[:, 0] != tr[:, 2])]
        xfs.append(
            (
                mesh,
                tr,
                np.array(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())),
            )
        )
uv = np.mgrid[3:360:8, 3:640:8].reshape(2, -1).T
dr = (
    np.column_stack(((uv[:, 1] - cx) / fx, (uv[:, 0] - cy) / fy, np.ones(len(uv))))
    @ T[:3, :3].T
)
rays = o.core.Tensor(np.c_[T[:3, 3] + 0.015 * dr, dr].astype("f"))
best = 1
for j, i in enumerate(choices):
    pose(j)
    scene = o.t.geometry.RaycastingScene(nthreads=2)
    for mesh, tr, xf in xfs:
        v = np.asarray(mesh.GetPointsAttr().Get()) @ xf[:3, :3] + xf[3, :3]
        q = ((v - T[:3, 3]) @ T[:3, :3])[:, 2]
        triangles = tr[(q[tr].min(1) < 0.22) & (q[tr].max(1) > 0.015)]
        if len(triangles):
            scene.add_triangles(
                o.core.Tensor(v.astype("f")), o.core.Tensor(triangles.astype("uint32"))
            )
    hits = scene.cast_rays(rays, nthreads=2)["t_hit"].numpy()
    score = (hits < 0.185).mean()
    if score < best:
        best = score
        rr = rot[i, :4]
        print("choice", int(i), "fraction", best, flush=True)
    if best == 0:
        break
if best > 0.015:
    raise RuntimeError(("residual near-camera sleeve coverage", best))
d["local"][:, a.js[:4], :3, :3] = rr
np.savez_compressed(out / "parked.npz", **d)
