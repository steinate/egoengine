"""Keep the loaded pads on a panel while the wrist and cuff stay above its sheet."""

import json
import numpy as np
import torch
from torch.nn import functional as F
from scipy.interpolate import make_interp_spline
import open3d as o3
from surface_fit import (
    HERE,
    geometry,
    Human,
    Hand,
    target,
    tensor,
    surface_skin,
    rotation,
    ease,
)
from surface_audit import evaluate
from lid_contact import distance
from continuous import metrics


def fit(key="close_the_package"):
    parts, table, _ = geometry(key)
    src = HERE / (key + "-surface-sheet")
    out = HERE / (key + "-surface-pads")
    out.mkdir(exist_ok=True)
    data = dict(np.load(src / "worker.npz"))
    info = json.load(open(src / "retarget.json"))
    faces = json.load(open(src / "faces.json"))
    fit_data = json.loads((src / "fit.json").read_text())
    for ci, c in enumerate(info["contacts"]):
        side = c["side"][0].upper()
        if side == "L":
            continue
        h = Human()
        tri, M = parts[c["link"]]
        b, e = c["start"], c["end_exclusive"]
        a = max(0, b - 22)
        k = min(len(M), e + 24)
        T = k - a
        m = tensor(M[a:k])
        t = np.arange(T)
        weight = tensor(
            ease(np.minimum((t - (b - a) + 18) / 18, ((e - a) + 18 - t) / 18))
        )
        full, dom, body = surface_skin(h, side, True)
        skin = Hand(h, side, data["local"][a:k], data["world_transform"], skin=full)
        P = np.concatenate(
            [
                skin.vertices(skin.local[i : i + 10]).cpu().numpy()
                for i in range(0, T, 10)
            ]
        )
        lp = (P - M[a:k, None, :3, 3]) @ M[a:k, :3, :3]
        lo, hi = tri.min((0, 1)), tri.max((0, 1))
        # Orthographic native top-surface height raster in the rigid leaf frame.
        x = np.linspace(lo[0], hi[0], 128)
        y = np.linspace(lo[1], hi[1], 96)
        X, Y = np.meshgrid(x, y)
        orig = np.stack([X, Y, X * 0 + 0.30], axis=-1)
        direc = np.zeros_like(orig)
        direc[:, :, 2] = -1
        ray = o3.t.geometry.RaycastingScene(nthreads=2)
        ray.add_triangles(
            tri.reshape(-1, 3).astype("f"),
            np.arange(tri.size // 3, dtype="uint32").reshape(-1, 3),
        )
        Z = (
            0.30
            - ray.cast_rays(np.concatenate([orig, direc], axis=-1).astype("f"))[
                "t_hit"
            ].numpy()
        )
        H = tensor(np.where(np.isfinite(Z), Z, lo[2] - 0.12))[None, None]
        digits = [1, 2, 3]
        ixs = [np.flatnonzero(dom == skin.digits[3 * j + 2]) for j in digits]
        near = (
            (lp[:, :, :2] >= lo[:2] - 0.012) & (lp[:, :, :2] <= hi[:2] + 0.012)
        ).all(-1) & (lp[:, :, 2] < hi[2] + 0.018)
        ids = np.unique(
            np.r_[np.arange(5), np.where(near.any(0))[0][::2], np.concatenate(ixs)]
        )
        reduced = {
            s: (v[ids] if s != "tips" else np.arange(5)) for s, v in full.items()
        }
        hand = Hand(h, side, data["local"][a:k], data["world_transform"], skin=reduced)
        ixlist = [np.searchsorted(ids, ix) for ix in ixs]
        ref = target(key, c["link"], tri)[0]
        js = hand.arm[1:] + hand.digits
        limits = tensor(
            [[0.13, 0.13, 0.13], [0.16, 0.03, 0.03], [0.58, 0.58, 0.58]]
            + [[0.26, 0.17, 0.60]] * 15
        )
        knots = np.unique(np.r_[np.arange(0, T, 4), T - 1])
        S = tensor(make_interp_spline(knots, np.eye(len(knots)), k=3)(t))
        v = torch.zeros((len(knots), len(js), 3), device="cuda", requires_grad=True)
        opt = torch.optim.Adam([v], lr=0.022)

        def poses(at):
            delta = (
                (S[at] @ v.flatten(1)).reshape(len(at), -1, 3).tanh()
                * limits
                * weight[at, None, None]
            )
            l = hand.local[at].clone()
            l[:, js, :3, :3] = l[:, js, :3, :3] @ rotation(delta)
            return l

        for it in range(260):
            at = np.arange(it % 3, T, 3)
            p = hand.vertices(poses(at))
            L = (p - m[at, None, :3, 3]) @ m[at, :3, :3]
            u = (L[:, :, :2] - tensor(lo[:2])) / tensor(hi[:2] - lo[:2])
            height = F.grid_sample(
                H,
                (u * 2 - 1)[None],
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0, 0]
            edge = torch.maximum(
                (L[:, :, :2] - tensor(hi[:2])).amax(2),
                (tensor(lo[:2]) - L[:, :, :2]).amax(2),
            )
            depth = (
                torch.minimum(height + 0.00035 - L[:, :, 2], 0.001 - edge).relu() * 100
            )
            loss = (
                58 * (depth.square().amax(1).mean() + depth.square().max())
                + 2.8 * (v[1:] - v[:-1]).square().mean()
            )
            for j, ix in zip(digits, ixlist):
                err = (L[:, ix] - tensor(ref[j])) * 100
                gap = (L[:, ix, 2] - height[:, ix] - 0.0009) * 100
                ds = (
                    12 * gap.square()
                    + 0.09 * err[:, :, :2].square().sum(-1)
                    + torch.relu(
                        (L[:, ix] - L[:, None, j]).norm(dim=-1) - 0.013
                    ).square()
                    * 1e6
                )
                loss += (
                    9 * (ds.topk(6, largest=False).values.mean(1) * weight[at]).mean()
                )
            loss += (
                0.3 * (v.square()).mean()
                + 0.55 * ((p - tensor(P[at][:, ids])) * 100).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it == 170:
                opt.param_groups[0]["lr"] = 0.006
        with torch.no_grad():
            data["local"][a:k] = poses(t).cpu().numpy()
        from surface_wrist import translate_wrist
        from scipy.ndimage import maximum_filter1d

        for verification in range(2):
            fullhand = Hand(h, side, data["local"], data["world_transform"], skin=full)
            p = np.concatenate(
                [
                    fullhand.vertices(fullhand.local[i : i + 12]).cpu().numpy()
                    for i in range(0, len(M), 12)
                ]
            )
            wrong, inside = distance((p - M[:, None, :3, 3]) @ M[:, :3, :3], tri)
            if verification == 0:
                dz = maximum_filter1d(np.where(wrong > 0.00004, wrong + 0.0001, 0.0), 3)
                data["local"] = translate_wrist(
                    h,
                    side,
                    data["local"],
                    data["world_transform"],
                    M[:, :3, 2] * dz[:, None],
                )
        faces["after"][ci] = dict(
            side=side,
            peak_inside_slab_mm=round(float(inside.max() * 1000), 3),
            loaded_wrong_side_mm=round(float(wrong[b:e].max() * 1000), 3),
            frames_inside_gt_1mm=int((inside > 0.001).sum()),
        )
        fit_data[side] = dict(after=metrics(fullhand, fullhand.local, [c]))
    np.savez_compressed(out / "worker.npz", **data)
    (out / "faces.json").write_text(json.dumps(faces))
    (out / "retarget.json").write_text(json.dumps(info))
    (out / "fit.json").write_text(json.dumps(fit_data))
    audit = json.load(open(src / "surface-audit.json"))
    audit["after"] = evaluate(key, out, parts, table)
    (out / "surface-audit.json").write_text(json.dumps(audit))
    print(audit["after"], faces["after"], flush=True)


if __name__ == "__main__":
    fit()
