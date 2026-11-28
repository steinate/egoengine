"""Distribute a regrasp correction across adjacent frames without changing the grip."""

import torch
import numpy as np
from stable_grasp import fk, gate
from solve_hoi import rotation, tensor


def refine(h, local, cs, parts):
    out = local.copy()
    for r in cs[-1:]:
        side = r["side"][0].upper()
        names = ("Clavicle", "Upperarm", "Forearm", "Hand")
        js = [h.idx(side + "_" + s) for s in names]
        a = max(0, r["start"] - 28)
        e = min(len(out), r["end_exclusive"] + 35)
        T = e - a
        g = fk(h, out[a:e])
        par = tensor(g[:, h.parents[js[0]]])
        src = tensor(out[a:e][:, js])
        pads = [h.idx(side + "_" + n + "3") for n in ("Thumb", "Index", "Mid")]
        palm = g[:, js[-1]]
        offsets = tensor(
            np.stack([(np.linalg.inv(palm) @ g[:, j])[:, :3, 3] for j in pads], 1)
        )
        tip0 = tensor(g[:, :, :, 3][:, pads, :3])
        base = tensor(g[:, :, :, 3][:, js, :3])
        M = tensor(parts[r["link"]][1][a:e])
        w = gate(np.minimum(np.arange(T) / 12, (T - 1 - np.arange(T)) / 12))
        fade = tensor(w)[:, None, None]
        lim = tensor(
            [
                [0.085, 0.085, 0.085],
                [0.16, 0.16, 0.16],
                [0.22, 0.04, 0.04],
                [0.27, 0.27, 0.27],
            ]
        )
        v = torch.zeros((T, 4, 3), device="cuda", requires_grad=True)
        opt = torch.optim.Adam([v], lr=0.012)

        def mapped():
            R = src[:, :, :3, :3] @ rotation(v.tanh() * lim * fade)
            mat = src.clone()
            mat[:, :, :3, :3] = R
            chain = []
            p = par
            for i in range(4):
                p = p @ mat[:, i]
                chain.append(p)
            return R, torch.stack(chain, 1)

        def diff2(z):
            return z[:-2] - 2 * z[1:-1] + z[2:]

        def robust(x):
            raw = x.square().sum(-1)
            return raw.mean() + 0.5 * raw.topk(max(3, len(x) // 12)).values.mean()

        for it in range(950):
            R, F = mapped()
            P = F[:, :, :3, 3]
            hand = F[:, -1, :3, :3]
            tips = (offsets @ hand.transpose(1, 2)) + P[:, -1, None]
            pad_error = (tips - tip0) * 1000
            pad_dist = pad_error.norm(dim=-1)
            elbow = diff2(P[:, 2]) * 1000
            shoulder = diff2(P[:, 1]) * 1000
            smooth_hand = (
                diff2((P[:, -1, None] - M[:, None, :3, 3]) @ M[:, :3, :3])[:, 0] * 1000
            )
            loss = robust(elbow) + 0.3 * robust(shoulder) + 0.23 * robust(smooth_hand)
            loss += (
                3.7 * torch.relu(pad_dist - 0.18).square().mean()
                + 0.7 * pad_error.square().mean()
            )
            loss += (
                0.0007 * ((P - base) * 1000).square().mean()
                + 0.17 * (v[1:] - v[:-1]).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it == 600:
                opt.param_groups[0]["lr"] = 0.004
        with torch.no_grad():
            R, _ = mapped()
            for i, j in enumerate(js):
                out[a:e, j, :3, :3] = R[:, i].cpu().numpy()
    return out
