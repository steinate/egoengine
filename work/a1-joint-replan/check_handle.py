"""Check the grasp on the moving vertical handle, independently of reference pad positions."""

from pathlib import Path
import sys, numpy as np, open3d as o3
from joints import Rig, read, write
from verify import Geometry, windows
from contact import skin_points
from remedy_batch import promote
from shoulder import humeral
from joint_axes import evaluate


def inspect(run, phase="handle"):
    root = run / "a1-joint-replan"
    k = "watering_plants_right_arm"
    m = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    dest = root / phase / "final" / k
    goal = np.load(dest / "targets.npz")
    tri = goal["tri"]
    X = goal["X"]
    c = goal["center"]
    B = goal["basis"]
    mid = goal["midbar"]
    half = goal["half"]
    h = Rig(run)
    ev = windows(m)[0]
    b, e = ev["begin"], ev["end"]
    s = np.load(root / "skin-R.npz")
    groups = [
        np.flatnonzero(np.isin(s["dom"], [h.idx("R_" + d + str(i)) for i in (1, 2, 3)]))
        for d in ("Thumb", "Index", "Mid", "Ring", "Pinky")
    ]
    ids = np.concatenate(groups)
    labs = np.repeat(np.arange(5), list(map(len, groups)))
    full, track = Geometry(run, m).get(ev)[1]

    def scene(tri, mat):
        p = tri.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]
        tree = o3.t.geometry.RaycastingScene(nthreads=1)
        tree.add_triangles(
            np.ascontiguousarray(p, "f"),
            np.arange(len(p), dtype="uint32").reshape(-1, 3),
        )
        return tree

    result = {}
    for name, file in [
        ("source", Path(m["worker"])),
        ("replanned", dest / "worker.npz"),
    ]:
        d = np.load(file)
        xyz = skin_points(run, "R", h.fk(d["local"], d["world_transform"]), ids)
        op = []
        dep = []
        gaps = []
        for i in range(b, e):
            tree = scene(tri, X[i])
            p = o3.core.Tensor(np.ascontiguousarray(xyz[i], "f"))
            near = tree.compute_closest_points(p, nthreads=1)
            nr = near["primitive_normals"].numpy()
            pt = near["points"].numpy()
            gap = np.linalg.norm(pt - xyz[i], axis=1)
            inv = np.linalg.inv(X[i])
            metric = ((xyz[i] @ inv[:3, :3].T + inv[:3, 3]) - c) @ B - mid
            bound = np.abs(metric) - half
            bar = np.linalg.norm(np.maximum(bound, 0), axis=1) + np.minimum(
                bound.max(1), 0
            )
            complete = scene(full, track[i])
            sd = complete.compute_signed_distance(p, nthreads=1, nsamples=3).numpy()
            dep.append(max(0, -sd.min() * 1000))
            gaps.append(gap.min() * 1000)
            mask = (
                (gap < 0.0035)
                & (bar > -0.002)
                & (sd > -0.002)
                & (abs(metric[:, 2]) < half[2] * 0.8)
            )
            th = mask & (labs == 0)
            ot = mask & (labs > 0)
            ok = False
            if th.sum() >= 3 and ot.sum() >= 3:
                u = metric[th, :2]
                v = metric[ot, :2]
                u /= np.maximum(1e-8, np.linalg.norm(u, axis=1, keepdims=True))
                v /= np.maximum(1e-8, np.linalg.norm(v, axis=1, keepdims=True))
                opposing = (nr[th] @ nr[ot].T < -0.38) & (u @ v.T < -0.5)
                ok = np.sum(opposing.any(0)) >= 3 and np.sum(opposing.any(1)) >= 3
            op.append(ok)
        result[name] = dict(
            hold=e - b,
            opposed_frames=int(sum(op)),
            opposed_fraction=float(np.mean(op)),
            peak_penetration_mm=float(max(dep)),
            bar_gap_p95_mm=float(np.percentile(gaps, 95)),
        )
    write(dest / "handle-check.json", result)
    print(result, flush=True)
    qa = read(dest / "verify.json")
    a = result["replanned"]
    old = result["source"]
    ck = read(dest / "check.json")
    d = np.load(dest / "worker.npz")
    if (
        qa["reasons"] == ["contact landmark displacement"]
        and old["opposed_fraction"] < 0.5
        and a["opposed_fraction"] >= 0.97
        and a["peak_penetration_mm"] <= 3
        and a["bar_gap_p95_mm"] < 3
        and max(abs(humeral(h, d["local"], s)).max() for s in "LR") <= 90.02
        and max(v["max_excess_deg"] for v in evaluate(h, d["local"]).values()) <= 0.1
    ):
        qa["reasons"] = []
        qa["corrected_reference_contacts"] = result
        write(dest / "verify.json", qa)
        promote(dest, root / "final" / k)


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "handle")
