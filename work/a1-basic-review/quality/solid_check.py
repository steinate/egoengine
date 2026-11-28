"""Audit both Worker hands and sleeves against convex collision pieces in object coordinates."""

import argparse
import numpy as np
from scipy.spatial import ConvexHull
from pathlib import Path
from quality import ArmSkin, Human, write
from articulated_contact import TASKS


def inside(points, hulls):
    flat = points.reshape(-1, 3)
    deepest = np.zeros(len(flat))
    normal = np.zeros_like(flat)
    for h in hulls:
        lo = h.min(0)
        hi = h.max(0)
        select = np.flatnonzero(np.all((flat >= lo) & (flat <= hi), axis=1))
        if not len(select):
            continue
        planes = ConvexHull(h).equations
        for idx in np.array_split(select, max(1, len(select) // 1000)):
            d = flat[idx] @ planes[:, :3].T + planes[:, 3]
            face = d.argmax(1)
            depth = -d[np.arange(len(idx)), face]
            change = depth > deepest[idx]
            deepest[idx[change]] = depth[change]
            normal[idx[change]] = planes[face[change], :3]
    return deepest.reshape(points.shape[:-1]), normal.reshape(points.shape)


def audit(task, folder, fixture):
    key, _, active = TASKS[task]
    with np.load(folder / "worker.npz") as source:
        data = dict(source)
    z = dict(np.load(folder / "probe.npz"))
    z.update(dict(np.load(fixture)))
    report = {}
    witnesses = {}
    for s in [active, "L" if active == "R" else "R"]:
        hand = ArmSkin(Human(), s, data["local"], data["world_transform"], True)
        pts = np.concatenate(
            [
                hand.vertices(slice(i, i + 20))[0].cpu().numpy()
                for i in range(0, len(data["local"]), 20)
            ]
        )
        report[s] = {}
        for name, M, hulls in [
            ("link", z["T"], [v for k, v in z.items() if k.startswith("obj_")]),
            (
                "housing",
                np.broadcast_to(z["housing_pose"], z["T"].shape),
                [v for k, v in z.items() if k.startswith("housing_piece_")],
            ),
        ]:
            obj = (pts - M[:, None, :3, 3]) @ M[:, :3, :3]
            penetration, normals = inside(obj, hulls)
            idx = np.argmax(penetration, axis=1)
            report[s][name + "_deepest_mm"] = round(float(penetration.max() * 1000), 3)
            report[s][name + "_over_2mm_frames"] = int(
                (penetration.max(1) > 0.002).sum()
            )
            witnesses[s + "_" + name + "_idx"] = idx
            witnesses[s + "_" + name + "_depth"] = penetration[np.arange(len(idx)), idx]
            witnesses[s + "_" + name + "_normal"] = (
                normals[np.arange(len(idx)), idx, None]
                @ M[:, :3, :3].transpose(0, 2, 1)
            )[:, 0]
        report[s]["table_deepest_mm"] = max(
            0, round(float(z["table"] - pts[:, :, 2].min()) * 1000, 3)
        )
    write(folder / "solid-check.json", report)
    np.savez_compressed(folder / "witness.npz", **witnesses)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("folder", type=Path)
    p.add_argument("fixture", type=Path)
    audit(**vars(p.parse_args()))
