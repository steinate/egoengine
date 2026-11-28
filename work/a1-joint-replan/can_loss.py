"""Fit the thumb and opposing fingers to distinct side-wall patches on the recorded cans."""

import numpy as np
import torch
from torch.nn.functional import relu
from quality import tensor, HERE
from verify import windows


class CanGrip:
    def __init__(self, arm, m):
        self.items = []
        self.arm = arm
        self.groups = [
            np.flatnonzero(np.isin(arm.dom, arm.js[4 + 3 * j : 7 + 3 * j]))
            for j in range(5)
        ]
        self.cols = np.unique(
            np.concatenate(
                [np.arange(5)] + [v[:: max(1, len(v) // 48)] for v in self.groups]
            )
        )
        self.cf = arm.coeff[:, self.cols].contiguous()
        for e in windows(m):
            if e["side"][0].upper() != arm.side or e.get("object") not in ("b1", "b11"):
                continue
            b = e["begin"]
            end = e["end"]
            fr = np.arange(b, end)
            mid = (b + end) // 2
            dr = HERE / m["key"] / "objects" / e["object"]
            tri = np.load(dr / "tri.npz")["tri"]
            T = np.load(dr / "field.npz")["T"]
            p, _ = arm.vertices([mid], coef=self.cf)
            local = (p[0].detach().cpu().numpy() - T[mid, :3, 3]) @ T[mid, :3, :3]
            ax = np.array([0, 2])
            lo = tri.min((0, 1))
            hi = tri.max((0, 1))
            ctr = (lo + hi) / 2
            rad = 0.25 * ((hi - lo)[0] + (hi - lo)[2])
            sampled = [np.flatnonzero(np.isin(self.cols, inds)) for inds in self.groups]
            tp = local[sampled[0]].mean(0)
            fp = np.mean([local[g].mean(0) for g in sampled[1:]], 0)
            direction = (tp - fp)[ax]
            angle = np.arctan2(direction[1], direction[0])
            order = (
                np.sign(
                    np.cross(
                        np.r_[direction, 0],
                        np.r_[
                            (local[sampled[1]].mean(0) - local[sampled[-1]].mean(0))[
                                ax
                            ],
                            0,
                        ],
                    )[2]
                )
                or 1
            )
            goals = []
            indices = []
            for j, (g, delta, dh) in enumerate(
                zip(
                    sampled,
                    [0, 135, 155, 175, 200],
                    [0.002, 0.019, 0.009, -0.002, -0.013],
                )
            ):
                t = angle + order * np.deg2rad(delta)
                target = ctr + np.array(
                    [np.cos(t) * (rad + 0.0008), dh, np.sin(t) * (rad + 0.0008)]
                )
                nearest = g[np.argsort(np.linalg.norm(local[g] - target, axis=1))[:3]]
                indices.append(nearest)
                goals.append(target)
            self.items.append(
                (
                    fr,
                    tensor(T[fr]),
                    indices,
                    tensor(np.array(goals)),
                    tensor(ctr),
                    rad,
                    float((hi[1] - lo[1]) / 2),
                )
            )

    def loss(self, p):
        result = 0
        for fr, T, cols, goal, center, radius, half_height in self.items:
            local = (p[fr] - T[:, None, :3, 3]) @ T[:, :3, :3]
            pts = torch.stack([local[:, ix].mean(1) for ix in cols], 1)
            err = (pts - goal[None]).norm(dim=2)
            result += (
                6500 * relu(err - 0.0010).square().mean()
                + 1200 * relu(err[:, :3] - 0.003).square().amax()
            )
            x = local - center
            sd = torch.maximum(
                x[:, :, [0, 2]].norm(dim=2) - radius, abs(x[:, :, 1]) - half_height
            )
            result += 8000 * relu(-0.0010 - sd).amax(1).square().mean()
        return result
