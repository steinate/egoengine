"""Contact-patch geometry and friction-ray virtual work about the published mechanism axis."""

from solve_hoi import *
from mechanism import root_series
from track import loadcache
import open3d as o3
import sys


def inspect(key, folder):
    out = HERE / folder
    data = dict(np.load(out / "worker.npz"))
    parts, z, raw = geometry(key)
    src, _ = inputs(key)
    ret = json.load(open(out / "retarget.json"))
    result = []
    traces = []
    for c in ret["contacts"]:
        part = c["link"]
        tri, mat = parts[part]
        b = c["start"]
        e = c["end_exclusive"]
        side = c["side"][0].upper()
        h = Hand(Human(), side, data["local"], data["world_transform"], dense=True)
        digits = c["digits"]
        skin = load_skin(h.h, side, dense=True)
        dom = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
        center = tri.reshape(-1, 3).mean(0)
        r = o3.t.geometry.RaycastingScene(nthreads=2)
        r.add_triangles(
            np.ascontiguousarray(tri.reshape(-1, 3), np.float32),
            np.arange(tri.size // 3, dtype="uint32").reshape(-1, 3),
        )
        finger_force = []
        gap_trace = []
        opposition = []
        pure_torque = []
        food = part == "food"
        if not food:
            suff = "-second" if part == "link1" else ""
            model = loadcache(
                json.load(open(src / ("tracking" + suff + ".json")))["cache"]
            )
            axis = unit(model["axis"])
            origin = model["origin"] * model["scale"]
            q = np.load(src / ("q-tracked" + suff + ".npy"))
            direction = np.sign(
                np.median(q[max(b, e - 8) : e]) - np.median(q[b : min(b + 8, e)])
            )
        for t in range(b, e, 3):
            v = h.vertices(h.local[t : t + 1])[0].cpu().numpy()
            local = (v - mat[t, :3, 3]) @ mat[t, :3, :3]
            pts = []
            normals = []
            dists = []
            for j in digits:
                digit = local[dom == h.digits[3 * j + 2]]
                selected = digit[
                    np.linalg.norm(digit - local[h.tips[j]], axis=1) < 0.012
                ]
                ans = r.compute_closest_points(
                    o3.core.Tensor(selected.astype("f")), nthreads=2
                )
                closest = ans["points"].numpy()
                ds = np.linalg.norm(selected - closest, axis=1)
                idx = ds.argmin()
                n = ans["primitive_normals"].numpy()[idx].copy()
                orient = closest[idx] - center if food else digit.mean(0) - closest[idx]
                if n @ orient < 0:
                    n = -n
                pts.append(closest[idx])
                normals.append(n)
                dists.append(ds[idx])
            pts = np.array(pts)
            normals = np.array(normals)
            dists = np.array(dists)
            present = dists <= 0.005
            required = present[:2].all() if 0 in digits else present.sum() >= 2
            gap_trace.append(dists[:2].max() if 0 in digits else np.sort(dists)[1])
            if 0 in digits:
                opposition.append(bool(required and normals[0] @ normals[1] < -0.25))
            if c["mode"] == "turn":
                residual = (
                    cone_residual(
                        pts[present],
                        normals[present],
                        np.zeros(3),
                        axis * direction,
                        origin,
                    )
                    if required
                    else 1.0
                )
                pure_torque.append(residual < 0.2)
            if not required:
                finger_force.append(False)
                continue
            pts, normals = pts[present], normals[present]
            if food:
                force = np.array([0.0, 0.0, 1.0]) @ mat[t, :3, :3]
                residual = cone_residual(
                    pts, normals, force, np.zeros(3), tri.reshape(-1, 3).mean(0)
                )
                finger_force.append(residual < 0.2)
            else:
                # Virtual work of a unit force at each contact, positive in the requested joint direction.
                move = (
                    np.tile(axis, (len(pts), 1))
                    if model["prism"]
                    else np.cross(axis, pts - origin)
                )
                move = direction * unit(move)
                push = np.sum(-normals * move, axis=-1)
                friction = 0.6 * np.sqrt(np.maximum(0, 1 - push**2))
                finger_force.append(bool(np.max(push + friction) > 0.10))
        traces.append(
            dict(
                side=side,
                frame=list(range(b, e, 3)),
                gap=(np.asarray(gap_trace) * 1000).tolist(),
                supported=np.asarray(finger_force, dtype=int).tolist(),
                opposed=np.asarray(opposition, dtype=int).tolist(),
            )
        )
        result.append(
            dict(
                side=side,
                mode=c["mode"],
                start=b,
                end_exclusive=e,
                samples=len(gap_trace),
                exact_patch_contact_pct=round(
                    100 * float(np.mean(np.array(gap_trace) <= 0.005)), 1
                ),
                p95_gap_mm=round(np.quantile(gap_trace, 0.95) * 1000, 2),
                directional_support_pct=round(float(np.mean(finger_force)) * 100, 1),
                balanced_torque_pct=(
                    round(float(np.mean(pure_torque)) * 100, 1) if pure_torque else None
                ),
                opposed_normals_pct=(
                    round(float(np.mean(opposition)) * 100, 1) if opposition else None
                ),
            )
        )
    (out / "load-trace.json").write_text(json.dumps(traces))
    (out / "interaction.json").write_text(json.dumps(result, indent=2))
    print(key, result, flush=True)


if __name__ == "__main__":
    inspect(*sys.argv[1:])
