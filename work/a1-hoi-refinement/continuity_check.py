"""Check the delivered mesh, including signed lid-side and real pad-to-lid distances."""

import json
import numpy as np
from continuous import HERE, Hand, Human, VERSION, geometry, inputs, unit
from validate import validate
from interaction import inspect
from windows import windows
from worker_skin import load_skin


def laptop_check(key, folder):
    import open3d as o3

    out = HERE / folder
    w = dict(np.load(out / "worker.npz"))
    info = json.load(open(out / "retarget.json"))
    b, e = info["contacts"][0]["start"], info["contacts"][0]["end_exclusive"]
    lip = json.load(open(out / "motion.json"))["lip"]
    o = np.array(lip["origin"])
    n = np.array(lip["normal"])
    parts, z, raw = geometry(key)
    tri, M = parts["link0"]
    q = np.rad2deg(np.load(inputs(key)[0] / "q-tracked.npy"))
    rise = np.flatnonzero(q > np.median(q[:b]) + 1)[0]
    ray = o3.t.geometry.RaycastingScene()
    ray.add_triangles(
        tri.reshape(-1, 3).astype("f"),
        np.arange(tri.size // 3, dtype="uint32").reshape(-1, 3),
    )
    gaps = []
    sides = []
    inside = []
    skin = load_skin(Human(), "R", True)
    dom = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
    H = Hand(Human(), "R", w["local"], w["world_transform"], dense=True)
    for a in range(0, len(q), 16):
        v = H.vertices(H.local[a : a + 16]).cpu().numpy()
        local = (v - M[a : a + 16, :3, 3][:, None]) @ M[a : a + 16, :3, :3]
        for block in local:
            g = []
            ss = []
            ed = []
            for j in range(3):
                digit = block[dom == H.digits[3 * j + 2]]
                pad = digit[np.linalg.norm(digit - block[H.tips[j]], axis=1) < 0.012]
                gap = ray.compute_distance(pad.astype("f")).numpy().min() * 1000
                g.append(float(gap))
                ss.append(float((digit.mean(0) - lip["mid"][j]) @ n) * 1000)
                ed.append(
                    float(
                        (lip["edge"] - (block[H.tips[j]] - o) @ lip["outward"]) * 1000
                    )
                )
            gaps.append(g)
            sides.append(ss)
            inside.append(ed)
    g = np.array(gaps)
    s = np.array(sides)
    r = np.array(inside)
    ok = (
        (g[:, 0] < 5)
        & (g[:, 1] < 5)
        & (s[:, 0] > 0)
        & (s[:, 1] < 0)
        & (r[:, 1] > 0)
        & (r[:, 1] < 16)
    )
    established = next((i for i in range(b - 24, e - 4) if np.all(ok[i : i + 5])), None)
    audit = dict(
        first_sustained_opposed_edge_frame=established,
        first_one_degree_open_frame=int(rise),
        q0_deg=float(q[0]),
        qend_deg=float(q[-1]),
        support_pct=float(100 * ok[rise:e].mean()),
        thumb_above_pct=float(100 * (s[rise:e, 0] > 0).mean()),
        index_below_pct=float(100 * (s[rise:e, 1] < 0).mean()),
        median_index_inset_mm=float(np.median(r[rise:e, 1])),
        p95_index_gap_mm=float(np.quantile(g[rise:e, 1], 0.95)),
        cases=[
            dict(
                frame=int(i),
                index_inset_mm=r[i, 1],
                index_gap_mm=g[i, 1],
                index_below_midplane_mm=-s[i, 1],
            )
            for i in [b - 68, b - 24, b - 12, b, rise, 225, 285, 309]
        ],
    )
    (out / "edge-check.json").write_text(json.dumps(audit, indent=2))
    print(audit, flush=True)
    side = HERE / (
        key + ("-edgeaction-side" if folder.endswith("-edgeaction") else "-lipside")
    )
    side.mkdir(exist_ok=True)
    anchors = M[:, :3, :3] @ np.mean(np.array(lip["targets"]), axis=0) + M[:, :3, 3]
    target = np.median(anchors, axis=0)
    target[2] += 0.014
    axis = unit(M[b, :3, :3] @ np.array(lip["axis"]))
    if axis[0] > 0:
        axis = -axis
    towards = unit(
        0.90 * axis + 0.33 * (M[b, :3, :3] @ lip["outward"]) + np.array([0, 0, 0.1])
    )
    eye = target + 0.57 * towards
    right = unit(np.cross([0, 0, 1], towards))
    up = np.cross(towards, right)
    mat = np.eye(4)
    mat[:3, :3] = np.stack([right, up, towards], axis=1)
    mat[:3, 3] = eye
    w["ego"] = mat
    np.savez_compressed(side / "worker.npz", **w)
    info["ego_focal_mm"] = 37.0
    (side / "retarget.json").write_text(json.dumps(info))


def check(key, version=VERSION):
    folder = key + "-" + version
    validate(key, folder)
    inspect(key, folder)
    windows(key, folder)
    if key == "open_the_laptop":
        laptop_check(key, folder)


if __name__ == "__main__":
    import sys

    check(*sys.argv[1:])
