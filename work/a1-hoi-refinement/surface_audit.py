"""Full-frame verification against native surface triangles, including distal patches and jacket."""

import json, sys
import numpy as np
import open3d as o3
from surface_fit import (
    old_dir,
    target,
    geometry,
    Hand,
    Human,
    surface_skin,
    HERE,
    door_clearance,
    tensor,
)
from solve_hoi import field, sdf
import torch


def evaluate(key, folder, parts, table, phase_samples=None):
    data = np.load(folder / "worker.npz")
    info = json.load(open(folder / "retarget.json"))
    rows = []
    scenepeak = {}
    garmentpeak = {}
    doorpeak = 0.0
    doorframes = set()
    for side in sorted({c["side"][0].upper() for c in info["contacts"]}):
        human = Human()
        skin, dom, body = surface_skin(human, side, True)
        h = Hand(human, side, data["local"], data["world_transform"], skin=skin)
        points = np.concatenate(
            [
                h.vertices(h.local[i : i + 16]).cpu().numpy()
                for i in range(0, len(h.local), 16)
            ]
        )
        dep = np.maximum(0.0, table - points[:, :, 2])
        scenepeak["table"] = max(
            scenepeak.get("table", 0), float(dep[:, :body].max()) * 1000
        )
        garmentpeak["table"] = max(
            garmentpeak.get("table", 0), float(dep[:, body:].max()) * 1000
        )
        for name, (tri, M) in parts.items():
            grid, lo, hi = field(tri, HERE / key / (name + "-solid-sdf.npz"))
            G = (tensor(grid)[None, None], tensor(lo), tensor(hi))
            for b in range(0, len(points), 20):
                pp = tensor(points[b : b + 20])
                dist = sdf(pp, (*G, tensor(M[b : b + 20])))
                for mapping, v in [
                    (scenepeak, dist[:, :body]),
                    (garmentpeak, dist[:, body:]),
                ]:
                    mapping[name] = max(
                        mapping.get(name, 0), float(torch.relu(-v).max()) * 1000
                    )
        for c in info["contacts"]:
            if c["side"][0].upper() != side:
                continue
            n = c["link"]
            tri, M = parts[n]
            tar, norm, door = target(key, n, tri)
            if door:
                B, front, lo, hi = door
                surface = tri[(tri @ B[0]).max(1) > front + 0.004]
                for b in range(0, len(points), 20):
                    P = points[b : b + 20]
                    m = M[b : b + 20]
                    lp = (P - m[:, None, :3, 3]) @ m[:, :3, :3]
                    behind = (
                        torch.relu(-door_clearance(tensor(lp), door))
                        .amax(1)
                        .cpu()
                        .numpy()
                        * 1000
                    )
                    doorpeak = max(doorpeak, float(behind.max()))
                    doorframes.update((b + np.flatnonzero(behind > 2)).tolist())
            else:
                surface = tri
            ray = o3.t.geometry.RaycastingScene(nthreads=2)
            ray.add_triangles(
                surface.reshape(-1, 3).astype("f"),
                np.arange(surface.size // 3, dtype="uint32").reshape(-1, 3),
            )
            e = c["end_exclusive"]
            b = c["start"]
            local = (points[b:e] - M[b:e, None, :3, 3]) @ M[b:e, :3, :3]
            digits = [0, 1, 2] if door else [1, 2, 3]
            gaps = []
            for digit in digits:
                ids = np.flatnonzero(dom == h.digits[3 * digit + 2])
                patch = local[:, ids]
                tip = local[:, h.tips[digit]]
                pr = ray.compute_closest_points(
                    np.ascontiguousarray(patch, dtype="f"), nthreads=2
                )
                hit = pr["points"].numpy()
                gap = np.linalg.norm(patch - hit, axis=-1)
                gap[np.linalg.norm(patch - tip[:, None], axis=-1) > 0.016] = np.inf
                if not door:
                    # Only credit the exposed upper face, safely inboard of the perimeter.
                    normal = pr["primitive_normals"].numpy()
                    gap[abs(normal[:, :, 2]) < 0.65] = np.inf
                    # Selecting the topmost ray hit distinguishes the two faces of thin flaps.
                    starts = hit.copy()
                    starts[:, :, 2] = 0.32
                    dirs = starts * 0
                    dirs[:, :, 2] = -1
                    ht = ray.cast_rays(
                        np.concatenate([starts, dirs], axis=2).astype("f")
                    )["t_hit"].numpy()
                    gap[abs(0.32 - ht - hit[:, :, 2]) > 0.0015] = np.inf
                    if key == "close_the_package":
                        gap[
                            (hit[:, :, 1] < tri[:, :, 1].min() + 0.009)
                            | (hit[:, :, 1] > tri[:, :, 1].max() - 0.009)
                            | (hit[:, :, 0] > tri[:, :, 0].max() - 0.009)
                            | (hit[:, :, 0] < tri[:, :, 0].min() + 0.009)
                        ] = np.inf
                    else:
                        center = (tri.min((0, 1)) + tri.max((0, 1))) / 2
                        gap[
                            np.linalg.norm(hit[:, :, :2] - center[:2], axis=-1) > 0.068
                        ] = np.inf
                # Third closest independent vertex resists isolated fingertip coincidences.
                gaps.append(np.partition(gap, 2, axis=1)[:, 2])
            arr = np.stack(gaps, axis=1)
            counts = (arr <= 0.003).sum(1)
            if phase_samples is not None:
                phase_samples[(side,b)]=arr.copy()
            rows.append(
                dict(
                    side=side,
                    start=b,
                    end=e,
                    n=len(arr),
                    all_three_pct=round(100 * np.mean(counts == 3), 1),
                    two_pct=round(100 * np.mean(counts >= 2), 1),
                    mean_fingers=round(float(counts.mean()), 2),
                )
            )
    return dict(
        rows=rows,
        skin_peak_mm=round(max(scenepeak.values()), 2),
        coat_peak_mm=round(max(garmentpeak.values()), 2),
        door_envelope_mm=round(doorpeak, 2),
        door_frames_over_2mm=len(doorframes),
    )


def run(key):
    parts, table, _ = geometry(key)
    out = HERE / (key + "-surface-fit")
    result = {
        k: evaluate(key, d, parts, table)
        for k, d in [("before", old_dir(key)), ("after", out)]
    }
    (out / "surface-audit.json").write_text(json.dumps(result, indent=2))
    print(key, result, flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
