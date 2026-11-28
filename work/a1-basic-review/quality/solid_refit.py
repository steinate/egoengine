"""Project the full native skin out of measured convex collisions, retaining the demonstrated grip."""

import argparse
from pathlib import Path
import shutil
import numpy as np
import torch
import torch.nn.functional as F
from quality import Human, ArmSkin, project_params, tensor
from solid_check import inside, TASKS


def refine(task, source, fixture, out, tolerance):
    d = dict(np.load(source / "worker.npz"))
    z = dict(np.load(source / "probe.npz"))
    z.update(dict(np.load(fixture)))
    eye = np.broadcast_to(z["housing_pose"], z["T"].shape)
    shapes = [
        (z["T"], [v for k, v in z.items() if k.startswith("obj_")]),
        (eye, [v for k, v in z.items() if k.startswith("housing_piece_")]),
    ]
    out.mkdir(parents=True, exist_ok=True)
    pose = d["local"].copy()
    for side in ("L", "R"):
        model = ArmSkin(Human(), side, pose, d["world_transform"], True)
        ref = project_params(model.params())
        q = ref.clone().requires_grad_(True)
        opt = torch.optim.Adam([q], lr=0.0025)
        for epoch in range(12):
            constraints = []
            with torch.no_grad():
                xyz = np.concatenate(
                    [
                        model.vertices(slice(i, i + 15), q[i : i + 15])[0].cpu().numpy()
                        for i in range(0, len(q), 15)
                    ]
                )
            for M, hulls in shapes:
                obj = (xyz - M[:, None, :3, 3]) @ M[:, :3, :3]
                depth, n = inside(obj, hulls)
                rows, ids = np.where(depth > tolerance)
                if not len(rows):
                    continue
                normals = (n[rows, ids, None] @ M[rows, :3, :3].transpose(0, 2, 1))[
                    :, 0
                ]
                target = (
                    xyz[rows, ids]
                    + (depth[rows, ids, None] - tolerance * 0.5) * normals
                )
                constraints.append((rows, ids, target, normals))
            if not constraints:
                break
            rows, ids, targets, normals = [np.concatenate(k) for k in zip(*constraints)]
            chosen, cols = np.unique(ids, return_inverse=True)
            coef = model.coeff[:, chosen].contiguous()
            targets, normals = tensor(targets), tensor(normals)
            reference_pos, _ = model.vertices(q=ref, coef=model.coeff[:, :5])
            for _ in range(30):
                bounded = project_params(q)
                pts, _ = model.vertices(q=bounded, coef=coef)
                sep = F.relu(((targets - pts[rows, cols]) * normals).sum(1))
                tips, _ = model.vertices(q=bounded, coef=model.coeff[:, :5])
                loss = 250 * sep.square().mean() + 35 * sep.max().square()
                loss += (
                    3 * (tips - reference_pos).square().sum(2).mean()
                    + 0.0004 * (bounded - ref).square().mean()
                )
                loss += (
                    0.05
                    * (bounded[2:] - 2 * bounded[1:-1] + bounded[:-2]).square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    q.copy_(project_params(q))
            print(side, epoch, len(rows), flush=True)
        pose[:, model.js, :3, :3] = model.rotations(q).detach().cpu().numpy()
    d["local"] = pose
    np.savez_compressed(out / "worker.npz", **d)
    shutil.copyfile(source / "retarget.json", out / "retarget.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("source", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tolerance", type=float, default=0.0012)
    refine(**vars(p.parse_args()))
