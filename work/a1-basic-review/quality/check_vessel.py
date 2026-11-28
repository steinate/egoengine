"""Audit every frame for glass penetration, opposed surface contact and wrist motion."""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from quality import HERE, LAYOUT, Human, ArmSkin, read, write, tensor, table_distance
from fit import events, interval
from affordance import surface_samples
from vessel_geometry import Exterior, angles


def check(h, key, root):
    p = root / key
    src = read(p / "source.json")
    dr = HERE / key / "objects/decanter"
    T = np.load(dr / "field.npz")["T"]
    tri = np.load(dr / "tri.npz")["tri"]
    ext = Exterior(tri, T[0, 2, :3])
    surf, _ = surface_samples(tri, 230000)
    tree = cKDTree(surf)
    side = "L" if "_left" in key else "R"
    fit = read(LAYOUT / key / "fit.json")
    b, e = interval(events(fit, side)[0])
    t = np.arange(len(T))
    reports = {}
    for label, path in [("before", src["worker"]), ("after", p / "worker.npz")]:
        d = np.load(path)
        a = ArmSkin(h, side, d["local"], d["world_transform"])
        pressed = []
        depth = []
        table = []
        glob = []
        margins = []
        # Only accept skin on the outside at a human-graspable neck height.
        frac = (ext.h - ext.h[0]) / np.ptp(ext.h)
        groups = [
            np.flatnonzero(np.isin(a.dom, a.js[4 + 3 * j : 7 + 3 * j]))
            for j in range(5)
        ]
        for ii in np.array_split(t, 30):
            verts, g = a.vertices(ii)
            tbl = table_distance(verts, fit)
            glob.extend(g[:, a.ids[a.js[3]], :3, :3].cpu().numpy())
            table.extend(tbl.amin(1).cpu().numpy())
            local = (verts - tensor(T[ii, None, :3, 3])) @ tensor(T[ii, :3, :3])
            sd = ext.distance(local).cpu().numpy()
            depth.extend(sd.min(1))
            loc = local.cpu().numpy()
            coords = loc @ ext.B
            for frame, dist, xyz in zip(coords, sd, loc):
                directions = []
                for ids in groups:
                    fs = (frame[ids, 2] - ext.h[0]) / np.ptp(ext.h)
                    near = ids[
                        (dist[ids] > -0.002)
                        & (dist[ids] < 0.0035)
                        & (fs > 0.46)
                        & (fs < 0.79)
                    ]
                    if len(near):
                        near = near[tree.query(xyz[near], k=1)[0] < 0.0035]
                    if len(near) < 3:
                        directions.append(None)
                        continue
                    xy = frame[near, :2] - np.stack(
                        [
                            np.interp(frame[near, 2], ext.h, ext.center[:, j])
                            for j in (0, 1)
                        ],
                        1,
                    )
                    directions.append(
                        xy
                        / np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 1.0e-8)
                    )
                dots = []
                if directions[0] is not None:
                    for other in directions[1:]:
                        if other is not None:
                            dots.append(
                                float(
                                    np.median(directions[0], axis=0)
                                    @ np.median(other, axis=0)
                                )
                            )
                pressed.append(bool(dots and min(dots) < -0.32))
        R = d["local"][:, a.js[3], :3, :3]
        G = np.asarray(glob)
        dep = np.array(depth)
        valid = np.array(pressed)
        reports[label] = dict(
            peak_inside_mm=round(max(0, -1000 * float(dep.min())), 2),
            over_3mm=int((dep < -0.003).sum()),
            deepest_frame=int(dep.argmin()),
            opposed_skin_frames=int(valid[b:e].sum()),
            hold_frames=e - b,
            opposed_fraction=round(float(valid[b:e].mean()), 4),
            local_step_deg=round(float(angles(R[:-1], R[1:]).max()), 2),
            local_15_frames_deg=round(float(angles(R[:-15], R[15:]).max()), 2),
            world_step_deg=round(float(angles(G[:-1], G[1:]).max()), 2),
            lowest_skin_above_table_mm=round(1000 * float(min(table)), 2),
        )
    write(p / "skin-check.json", reports)
    print(key, reports, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key")
    p.add_argument("root", type=Path)
    args = p.parse_args()
    check(Human(), args.key, args.root)
