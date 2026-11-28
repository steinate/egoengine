"""Fit a thumb-led lift using the two scanned surfaces and the actual skinned hand."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import make_interp_spline
from scipy.ndimage import distance_transform_edt
import open3d as o3
from continuous import (
    HERE,
    Hand,
    Human,
    tensor,
    rotation,
    ease,
    geometry,
    field,
    sdf,
    metrics,
)
from worker_skin import load_skin

KEY = "open_the_laptop"
OLD = HERE / (KEY + "-edgeaction")
OUT = HERE / (KEY + "-thumb-lift")


class Lid:
    def __init__(self, tri, poses, lip):
        self.mat = poses
        self.basis = np.array([lip["axis"], lip["outward"], lip["normal"]]).T
        self.origin = np.array(lip["origin"])
        self.origin += self.basis @ np.array([0.179, lip["edge"], 0.0])
        xyz = (tri - self.origin) @ self.basis
        self.ray = o3.t.geometry.RaycastingScene()
        self.ray.add_triangles(
            xyz.reshape(-1, 3).astype("f"),
            np.arange(xyz.size // 3, dtype="uint32").reshape(-1, 3),
        )
        self.low = np.array([-0.20, -0.26])
        self.high = np.array([0.20, 0.04])
        uv = np.stack(
            np.meshgrid(
                np.linspace(*[self.low[0], self.high[0]], 401),
                np.linspace(self.low[1], self.high[1], 301),
            ),
            axis=-1,
        )
        sides = []
        for s in [-1.0, 1.0]:
            start = np.concatenate([uv, np.full((*uv.shape[:2], 1), s * 0.08)], axis=2)
            beam = np.zeros_like(start)
            beam[:, :, 2] = -s
            hit = self.ray.cast_rays(np.concatenate([start, beam], 2).astype("f"))[
                "t_hit"
            ].numpy()
            sides.append(s * (0.08 - hit))
        valid = np.isfinite(sides[0]) & np.isfinite(sides[1])
        near = distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        self.map = tensor(np.stack([v[tuple(near)] for v in sides])[None])
        # The free edge and both side edges also have free space.
        self.foot = tensor(
            ((distance_transform_edt(~valid) - distance_transform_edt(valid)) * 0.001)[
                None, None
            ]
        )

    def local(self, p, ids):
        mat = tensor(self.mat[ids])
        return (
            (p - mat[:, :3, 3][:, None]) @ mat[:, :3, :3] - tensor(self.origin)
        ) @ tensor(self.basis)

    def surfaces(self, p):
        grid = (p[:, :, :2] - tensor(self.low)) / tensor(self.high - self.low) * 2 - 1
        maps = torch.cat([self.map, self.foot], 1)
        values = F.grid_sample(
            maps, grid[None], padding_mode="border", align_corners=True
        )[0]
        return values.unbind(0)

    def surface_at(self, xy):
        p = tensor(np.array([[[*xy, 0.0]]]))
        bot, top, _ = self.surfaces(p)
        return bot.item(), top.item()


def setup():
    w = dict(np.load(OLD / "worker.npz"))
    info = json.loads((OLD / "retarget.json").read_text())
    lip = json.loads((OLD / "motion.json").read_text())["lip"]
    parts, table, _ = geometry(KEY)
    h = Hand(Human(), "R", w["local"], w["world_transform"], dense=True)
    skin = load_skin(h.h, "R", True)
    dom = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
    return w, info, parts, table, h, dom, Lid(*parts["link0"], lip)


def fit():
    w, info, parts, table, h, dom, lid = setup()
    T = len(w["time"])
    OUT.mkdir(exist_ok=True)
    frame = np.unique(np.r_[np.arange(0, T, 4), T - 1])
    sub = len(frame)
    full = (h.ids, h.offset, h.weights)
    alltips = list(h.tips)
    # Include fingertip originals and all distal vertices in the optimizer. The audit uses every vertex.
    chosen = set(alltips) | set(np.where(np.isin(dom, h.digits[2::3]))[0])
    for j in np.unique(dom):
        chosen.update(np.flatnonzero(dom == j)[::4])
    selected = np.array(sorted(chosen))
    h.ids, h.offset, h.weights = [a[selected] for a in full]
    group = dom[selected]
    thumb = torch.as_tensor(np.isin(group, h.digits[:3]), device="cuda")
    fingertip = [np.where(selected == i)[0][0] for i in alltips]
    joints = h.arm + h.digits
    raw = h.local.clone()
    old = h.vertices(raw[frame]).detach()
    base = lid.local(old, frame)
    # Local offsets in metres, ordered across the hinge, out beyond the free edge, and above the lid.
    # The thumb approaches on the underside. Its proximal phalanx and the palm stay past the rim.
    ends = np.array(
        [
            [-0.014, -0.009, -0.008],
            [0.012, -0.008, 0.013],
            [0.035, -0.009, 0.014],
            [0.054, -0.003, 0.019],
            [0.068, 0.005, 0.021],
        ]
    )
    bone_goals = {
        h.arm[-1]: [0.025, 0.064, 0.048],
        h.digits[0]: [-0.020, 0.044, 0.024],
        h.digits[1]: [-0.020, 0.022, -0.003],
        h.digits[2]: [-0.016, 0.001, -0.011],
        h.digits[3]: [0.013, 0.032, 0.035],
        h.digits[4]: [0.013, 0.012, 0.024],
        h.digits[5]: [0.013, -0.004, 0.015],
        h.digits[6]: [0.034, 0.032, 0.036],
        h.digits[7]: [0.035, 0.010, 0.026],
        h.digits[8]: [0.034, -0.005, 0.016],
    }
    active = tensor(ease((frame - 74) / 66))[:, None, None]
    outshift = tensor(0.034 * (1 - ease((frame - 143) / 44)))[:, None, None] * tensor(
        [0, 1, 0]
    )
    grasp = tensor(ease((frame - 155) / 37))
    knots = np.unique(np.r_[np.arange(0, T, 9), T - 1])
    basis = make_interp_spline(knots, np.eye(len(knots)), k=3)(np.arange(T))
    B = tensor(basis[frame])
    V = torch.zeros(len(knots), len(joints), 3, device="cuda", requires_grad=True)
    bounds = tensor(
        [[0.28, 0.28, 0.3], [1.1, 1.1, 1.1], [1.15, 0.12, 0.18], [1.55, 1.55, 1.55]]
        + [[0.9, 0.8, 1.2], [0.52, 0.4, 1.06], [0.42, 0.36, 0.95]] * 5
    )
    fielddata = []
    for k, (tri, m) in parts.items():
        if k == "link0":
            continue
        g, lo, hi = field(tri, HERE / KEY / (k + "-solid-sdf.npz"))
        fielddata.append(
            (tensor(g)[None, None], tensor(lo), tensor(hi), tensor(m[frame]))
        )
    fixed = tensor(ease((np.arange(T) - 66) / 65))
    opt = torch.optim.Adam([V], lr=0.052)

    def pose(base, bs, act):
        loc = base.clone()
        corr = (
            (bs @ V.flatten(1)).reshape(len(bs), -1, 3).tanh()
            * bounds
            * act[:, None, None]
        )
        loc[:, joints, :3, :3] = base[:, joints, :3, :3] @ rotation(corr)
        return loc

    # In-plane separation lets the index and thumb support opposite faces without intertwining.
    xy = [[-0.014, -0.008], [0.012, -0.008], [0.033, -0.006]]
    touch = tensor(
        [
            [*v, lid.surface_at(v)[int(i > 0)] + (-0.0005 if i == 0 else 0.0007)]
            for i, v in enumerate(xy)
        ]
    )
    target = (1 - active) * base[:, fingertip] + active * (
        tensor(ends)[None] + outshift
    )
    for it in range(710):
        p = h.vertices(pose(raw[frame], B, fixed[frame]))
        v = lid.local(p, frame)
        bot, top, edge = lid.surfaces(v)
        # For every thumb vertex require either free space outside the footprint or underside clearance.
        # All other vertices must route above, or go around the edge.
        clearance = torch.maximum(
            edge, torch.where(thumb[None], bot - v[:, :, 2], v[:, :, 2] - top)
        )
        coll = torch.relu((0.0006 - clearance) * 100).square()
        true_depth = torch.stack(
            [sdf(p, f) for f in fielddata] + [p[:, :, 2] - table]
        ).amin(0)
        shell = torch.relu((0.0005 - true_depth) * 100).square().amax(1)
        loss = 3 * ((v[:, fingertip] - target) * 100).square().mean()
        for j, g in bone_goals.items():
            use = group == j
            before = base[:, use].mean(1)
            goal = (1 - active[:, 0]) * before + active[:, 0] * (
                tensor(g) + outshift[:, 0]
            )
            loss += 0.24 * ((v[:, use].mean(1) - goal) * 100).square().mean()
        for j in range(3):
            patch = v[:, group == h.digits[3 * j + 2]]
            diff = (patch - (touch[j] + outshift)) * 100
            # Nearest real skin point, with a second cost to keep the whole distal phalanx on its side.
            ds = diff.square().sum(-1).topk(3, largest=False).values.mean(1)
            loss += 5.0 * (ds * grasp).mean()
        loss += (
            13 * coll.amax(1).mean()
            + 9 * coll.amax(1).topk(8).values.mean()
            + 3 * shell.mean()
            + 4 * shell.topk(8).values.mean()
        )
        acc = ((p[2:] - 2 * p[1:-1] + p[:-2]) * 100).square().sum(-1).amax(1)
        loss += (
            0.13 * acc.mean()
            + 0.10 * acc.topk(8).values.mean()
            + 0.32 * V.square().mean()
            + 1.8 * (V[1:] - V[:-1]).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it in (295, 530):
            opt.param_groups[0]["lr"] *= 0.42
        if it % 200 == 0:
            print("fit", it, float(loss), float(coll.max()), flush=True)
    w["local"] = pose(raw, tensor(basis), fixed).detach().cpu().numpy()
    for name in ["ego", "front", "time", "source_frame", "world_transform"]:
        assert np.array_equal(w[name], np.load(OLD / "worker.npz")[name])
    np.savez_compressed(OUT / "worker.npz", **w)
    (OUT / "retarget.json").write_text(json.dumps(info))
    side = Path(str(OUT) + "-side")
    side.mkdir(exist_ok=True)
    sw = np.load(Path(str(OLD) + "-side") / "worker.npz")
    w["ego"] = sw["ego"]
    np.savez_compressed(side / "worker.npz", **w)
    (side / "retarget.json").write_bytes(
        (Path(str(OLD) + "-side") / "retarget.json").read_bytes()
    )


if __name__ == "__main__":
    fit()
