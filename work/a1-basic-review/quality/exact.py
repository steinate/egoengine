"""Confirm near-field opening distances and worst sampled contacts on the original triangle mesh."""

from contacts import *
from objects import mesh_scene
import open3d as o3d


def nearest(scene, v):
    pts = o3d.core.Tensor(np.ascontiguousarray(v, dtype=np.float32))
    return scene.compute_signed_distance(pts, nthreads=3, nsamples=5).numpy()


def run(h, key):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    z = np.load(dr / "worker.npz")
    models = {}
    for s in "LR":
        a = ArmSkin(h, s, z["local"], z["world_transform"], True)
        v, _ = a.vertices(slice(0, 9))
        models[s] = (a, v.cpu().numpy())
    if fit["kind"] == "cloth":
        st = Usd.Stage.Open(fit["source"])
        m = UsdGeom.Mesh(st.GetPrimAtPath("/root/model/triangles"))
        faces = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        gap = {s: float("inf") for s in "LR"}
        for j in range(9):
            scene = mesh_scene(np.asarray(m.GetPointsAttr().Get(j + 1))[faces])
            for s in "LR":
                d = scene.compute_distance(
                    o3d.core.Tensor(models[s][1][j]), nthreads=3
                ).numpy()
                gap[s] = min(gap[s], float(d.min()))
        result = dict(
            opening_mm={s: gap[s] * 1000 for s in "LR"},
            opening_passed=all(x >= 0.008 for x in gap.values()),
        )
    else:
        shapes = object_data(key)
        open_ok = True
        deep = []
        records = {}
        for k, (vol, lo, hi, T) in shapes.items():
            scene = None
            for s, (a, opening) in models.items():
                t = T[:9].cpu().numpy()
                v = (opening - t[:, None, :3, 3]) @ t[:, :3, :3]
                lo0 = lo.cpu().numpy()
                hi0 = hi.cpu().numpy()
                lb = np.linalg.norm(
                    np.maximum(lo0 - v, 0) + np.maximum(v - hi0, 0), axis=-1
                )
                if lb.min() < 0.025:
                    scene = (
                        mesh_scene(np.load(dr / "objects" / k / "tri.npz")["tri"])
                        if scene is None
                        else scene
                    )
                    metric = float(nearest(scene, v[lb < 0.025]).min())
                else:
                    metric = float(lb.min())
                active = any(
                    x["object"] == k and interval(x)[0] == 0 for x in events(fit, s)
                )
                open_ok &= metric >= (-0.002 if active else 0.008)
                records[s + "/" + k] = {
                    "opening_mm": round(metric * 1000, 2),
                    "opening_metric": (
                        "exact" if lb.min() < 0.025 else "conservative box clearance"
                    ),
                }
                if (
                    read(dr / "contacts.json")[s]["objects"][k]["min_mm"]
                    >= -0.001 * 1000
                ):
                    continue
                worst = 0.0
                samples = None
                wf = None
                for i in range(0, len(a.body), 30):
                    sl = slice(i, i + 30)
                    world, _ = a.vertices(sl)
                    d = sdf(world, (vol, lo, hi, T[sl]))
                    val = float(d.min())
                    if val < worst:
                        flat = int(d.argmin())
                        frame = flat // d.shape[1]
                        samples = (
                            (
                                (world[frame] - T[i + frame, None, :3, 3])
                                @ T[i + frame, :3, :3]
                            )
                            .cpu()
                            .numpy()
                        )
                        wf = i + frame
                        worst = val
                if samples is None:
                    continue
                scene = (
                    mesh_scene(np.load(dr / "objects" / k / "tri.npz")["tri"])
                    if scene is None
                    else scene
                )
                ix = (
                    np.linalg.norm(
                        np.maximum(lo0 - samples, 0) + np.maximum(samples - hi0, 0),
                        axis=1,
                    )
                    < 0.006
                )
                actual = float(nearest(scene, samples[ix]).min())
                records[s + "/" + k].update(
                    worst_grid_frame=wf, exact_min_at_witness_mm=round(actual * 1000, 2)
                )
                if actual < -0.002:
                    deep.append([s, k, wf, round(actual * 1000, 2)])
        result = dict(
            opening_passed=bool(open_ok), records=records, deep_witnesses=deep
        )
    write(dr / "exact-contact.json", result)
    print(
        key, result["opening_passed"], len(result.get("deep_witnesses", [])), flush=True
    )


if __name__ == "__main__":
    h = Human()
    for r in read(LAYOUT / "tasks.json"):
        try:
            run(h, r["key"])
        except Exception:
            import traceback

            traceback.print_exc()
