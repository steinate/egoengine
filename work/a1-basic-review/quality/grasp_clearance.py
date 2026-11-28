"""Measure and optionally correct the worst native skin/object intersections at acquisition."""

from pathlib import Path
import argparse
import numpy as np
import torch
from quality import HERE, LAYOUT, ArmSkin, Human, project_params, read, write, tensor
from fit import object_data, sdf
from cup_search import export_probe


def inspect(folder, key, obj, side, rounds=0):
    seed = dict(np.load(folder / "worker.npz"))
    z = dict(np.load(folder / "probe.npz"))
    a = ArmSkin(Human(), side, seed["local"], seed["world_transform"], True)
    shapes = object_data(key)
    b, e = int(z["b"]), int(z["e"])
    ref = project_params(a.params())
    params = ref.clone()
    gshape = shapes[obj]
    history = []
    tips = a.vertices(coef=a.coeff[:, :5])[0].detach()
    for epoch in range(rounds + 1):
        reports = {}
        witness = {}
        for name, (field, lo, hi, T) in shapes.items():
            vals = []
            cols = []
            for start in range(0, len(params), 16):
                s = slice(start, start + 16)
                v, _ = a.vertices(s, q=params[s] if epoch else None)
                gap = sdf(v, (field, lo, hi, T[s]))
                bad, ii = gap.topk(6, dim=1, largest=False)
                cols.append(ii.cpu().numpy())
                vals.append(bad.cpu().numpy())
            cols = np.concatenate(cols)
            vals = np.concatenate(vals)
            mm = 1000 * vals[:, 0]
            i = mm.argmin()
            reports[name] = dict(
                max_penetration_mm=float(max(0, -mm[i])),
                worst_frame=int(i),
                precontact_penetration_mm=float(max(0, -mm[:b].min())),
                hold_penetration_mm=float(max(0, -mm[b:e].min())),
                frames_beyond_2mm=int((mm < -2).sum()),
                worst_skin_joint=(
                    a.h.short[a.dom[cols[i, 0]]] if a.dom[cols[i, 0]] >= 0 else "sleeve"
                ),
            )
            witness[name] = cols
        history.append(reports)
        if epoch == rounds:
            break
        q = params.clone().requires_grad_(True)
        opt = torch.optim.Adam([q], lr=0.006)
        fidx = torch.arange(len(params), device=q.device)[:, None]
        held = (fidx[:, 0] >= b) & (fidx[:, 0] < e)
        for it in range(95):
            bounded = project_params(q)
            loss = (
                0.0006 * (bounded - ref).square().mean()
                + 0.08 * torch.diff(bounded - ref, dim=0).square().mean()
                + 0.12 * torch.diff(bounded - ref, n=2, dim=0).square().mean()
            )
            # Gather active witnesses by frame. Keeping a shared vertex subset avoids
            # constructing the entire dense skinned mesh for every optimization step.
            for name, cols in witness.items():
                uniq, imap = np.unique(cols, return_inverse=True)
                imap = imap.reshape(cols.shape)
                pts, _ = a.vertices(q=bounded, coef=a.coeff[:, uniq].contiguous())
                seen = pts[fidx, torch.as_tensor(imap, device=q.device)]
                gap = sdf(seen, shapes[name])
                margin = torch.where(held, -0.001, 0.002) if name == obj else 0.003
                penalty = torch.relu((margin[:, None] if name == obj else margin) - gap)
                loss += 170 * penalty.square().mean() + 18 * penalty.max().square()
            pads, _ = a.vertices(q=bounded, coef=a.coeff[:, :5])
            loss += 14 * (pads - tips).square().sum(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                q.copy_(project_params(q))
        params = project_params(q.detach())
    out = folder / "clearance-fit" if rounds else folder
    out.mkdir(exist_ok=True)
    write(out / "clearance.json", history)
    if rounds:
        data = {**seed, "local": seed["local"].copy()}
        data["local"][:, a.js, :3, :3] = a.rotations(params).cpu().numpy()
        np.savez_compressed(out / "worker.npz", **data)
        export_probe(z, a.h, data, None, out / "probe.npz", side=side)
    print(key, folder.name, history[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("key")
    p.add_argument("obj")
    p.add_argument("side")
    p.add_argument("--rounds", type=int, default=0)
    x = p.parse_args()
    inspect(x.folder, x.key, x.obj, x.side, x.rounds)
