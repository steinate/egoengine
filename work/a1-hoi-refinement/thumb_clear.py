"""Clear the lateral approach to the laptop and refine the signed clearances through loading."""

import json
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter1d
from continuous import tensor, rotation, ease, project_rotations
from thumb_lift import KEY, OLD, OUT, setup, Hand, Human, sdf, field, HERE


def refine():
    _, info, parts, table, _, dom, lid = setup()
    w = dict(np.load(OUT / "worker.npz"))
    h = Hand(Human(), "R", w["local"], w["world_transform"], True)
    T = len(w["time"])
    joints = h.arm + h.digits
    frames = np.arange(0, T, 2)
    frames = np.unique(np.r_[frames, T - 1])
    basis = make_interp_spline(frames[::3], np.eye(len(frames[::3])), k=3)(
        np.clip(np.arange(T), 0, frames[::3][-1])
    )
    # Remove high-frequency wrist compensations before doing the clearance solve.
    base = w["local"].copy()
    base[:, joints, :3, :3] = project_rotations(
        gaussian_filter1d(base[:, joints, :3, :3], 1.9, axis=0, mode="nearest")
    )
    base = tensor(base)
    V = torch.zeros((basis.shape[1], len(joints), 3), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([V], lr=0.019)
    bounds = tensor(
        [[0.11, 0.11, 0.11], [0.21, 0.22, 0.21], [0.22, 0.045, 0.05], [0.53, 0.5, 0.55]]
        + [[0.32, 0.25, 0.44]] * 15
    )
    active = tensor(ease((np.arange(T) - 49) / 20))
    B = tensor(basis)

    def pose(ids):
        c = (
            (B[ids] @ V.flatten(1)).reshape(len(ids), -1, 3).tanh()
            * bounds
            * active[ids, None, None]
        )
        y = base[ids].clone()
        y[:, joints, :3, :3] = y[:, joints, :3, :3].clone() @ rotation(c)
        return y

    ref = h.vertices(h.local[frames]).detach()
    old = lid.local(ref, frames)
    contact = frames >= 170
    thumb = np.isin(dom, h.digits[:3])
    all_ids = (h.ids, h.offset, h.weights)
    regions = np.arange(len(dom))
    support_ids = []
    points = []
    for j, xy in enumerate([[-0.014, -0.008], [0.012, -0.008]]):
        surface = lid.surface_at(xy)[j]
        points.append(tensor([*xy, surface + (-0.00045 if j == 0 else 0.00045)]))
    # Select skin vertices nearest the thin panel at any frame, retaining all fingertips.
    for refresh in range(3):
        h.ids, h.offset, h.weights = all_ids
        with torch.no_grad():
            eligible = set(h.tips)
            for ix in np.array_split(np.arange(len(frames)), 10):
                a = frames[ix]
                v = lid.local(h.vertices(pose(a)), a)
                low, high, out = lid.surfaces(v)
                side = torch.where(
                    torch.as_tensor(thumb, device="cuda")[None],
                    low - v[:, :, 2],
                    v[:, :, 2] - high,
                )
                out = torch.maximum(
                    out,
                    torch.maximum(
                        tensor(lid.low) - v[:, :, :2], v[:, :, :2] - tensor(lid.high)
                    ).amax(-1),
                )
                close = torch.maximum(out, side)
                eligible.update(
                    close.amin(0).lt(0.012).nonzero().flatten().cpu().tolist()
                )
            for j in range(2):
                eligible.update(np.flatnonzero(dom == h.digits[j * 3 + 2]))
        sel = np.array(sorted(eligible))
        h.ids, h.offset, h.weights = [a[sel] for a in all_ids]
        t = torch.as_tensor(thumb[sel], device="cuda")[None]
        for i in range(170):
            y = pose(frames)
            p = h.vertices(y)
            v = lid.local(p, frames)
            low, high, out = lid.surfaces(v)
            out = torch.maximum(
                out,
                torch.maximum(
                    tensor(lid.low) - v[:, :, :2], v[:, :, :2] - tensor(lid.high)
                ).amax(-1),
            )
            side = torch.where(t, low - v[:, :, 2], v[:, :, 2] - high)
            clear = torch.maximum(side, out)
            pen = torch.relu((0.0012 - clear) * 100).square().amax(1)
            delta = ((p - ref[:, sel]) * 100).square().sum(-1)
            acc = ((p[2:] - 2 * p[1:-1] + p[:-2]) * 100).square().sum(-1).amax(1)
            loss = (
                42 * pen.mean()
                + 35 * pen.topk(9).values.mean()
                + 0.3 * delta.mean()
                + 0.15 * delta.amax(1).mean()
                + 0.46 * acc.mean()
                + 1.4 * acc.topk(9).values.mean()
                + 0.7 * V.square().mean()
                + 1.0 * (V[1:] - V[:-1]).square().mean()
            )
            for j, g in enumerate(points):
                patch = v[contact][:, dom[sel] == h.digits[3 * j + 2]]
                d = (
                    ((patch - g) * 100)
                    .square()
                    .sum(-1)
                    .topk(3, largest=False)
                    .values.mean(-1)
                )
                loss += 3 * d.mean() + 2 * d.topk(6).values.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        opt.param_groups[0]["lr"] *= 0.6
        print("clear", refresh, len(sel), loss.item(), pen.max().item(), flush=True)
    final = HERE / (KEY + "-thumb-clear")
    final.mkdir(exist_ok=True)
    w["local"] = pose(np.arange(T)).detach().cpu().numpy()
    np.savez_compressed(final / "worker.npz", **w)
    (final / "retarget.json").write_text(json.dumps(info))
    side = Path(str(final) + "-side")
    side.mkdir(exist_ok=True)
    oldside = Path(str(OLD) + "-side")
    w["ego"] = np.load(oldside / "worker.npz")["ego"]
    np.savez_compressed(side / "worker.npz", **w)
    (side / "retarget.json").write_bytes((oldside / "retarget.json").read_bytes())


if __name__ == "__main__":
    refine()
