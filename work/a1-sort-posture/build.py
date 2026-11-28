from baseline import freeze
from surface import *
import hashlib, shutil


def prepare(k):
    dr = WORK / k
    cfg, _ = freeze(RUN, k)
    src = REG / k / "views/tasks"
    d = dict(np.load(dr / "worker.npz"))
    mesh = read(dr / "route.json").get("display", {})
    model = make_model(
        k, d, mesh_mode=mesh.get("ego_mesh"), sleeve_start=mesh.get("sleeve_start")
    )
    tab, top = model[4:6]
    planes = np.vstack(([0, 0, 1, -top], -tab))
    m = cfg["views"]["tasks"]["input"].copy()
    m.update(mesh)
    new = dict(outside_planes=planes.tolist(), clearance_m=0.0004)
    m.update(
        worker=str(dr / "worker.npz"),
        worker_sha256=hashlib.sha256((dr / "worker.npz").read_bytes()).hexdigest(),
        worker_guard=new,
    )
    v = WORK / "review/tasks" / k
    v.mkdir(parents=True, exist_ok=True)
    write(v / "input.json", m)
    shutil.copyfile(src / "extrinsics.npz", v / "extrinsics.npz")
    rec = cfg["solver"]["parameters"].copy()
    rec.update(
        method="Collision-aware Worker standby and approach with native contact grip preserved",
        motion_sha256=m["worker_sha256"],
        posture=read(dr / "route.json"),
        worker_guard=new,
    )
    write(dr / "recipe.json", rec)


if __name__ == "__main__":
    prepare(sys.argv[1])
