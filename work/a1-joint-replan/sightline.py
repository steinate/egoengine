"""Measure clearance between the calibrated camera-to-grasp ray and the sleeved arm."""

import torch, numpy as np
from torch.nn.functional import relu
from quality import tensor


class LineOfSight:
    def __init__(self, run, key, arm, reference):
        from pathlib import Path

        self.cam = tensor(
            np.load(run / "a1-recorded-camera/tasks" / key / "extrinsics.npz")[
                "T_world_from_camera_cv"
            ][:, :3, 3]
        )
        v, _ = reference.vertices(coef=reference.coeff[:, :5])
        self.end = v.mean(1)
        self.js = [arm.ids[k] for k in arm.js[1:4]]
        self.grid = tensor(np.linspace(0, 1, 13))[None, :, None]

    def clearance(self, g):
        cam = self.cam
        delta = self.end - cam
        length = delta.norm(dim=1, keepdim=True).clamp_min(0.01)
        ray = delta / length
        pos = [g[:, j, :3, 3] for j in self.js]
        out = []
        for a, b, rad, stop in [
            (pos[0], pos[1], 0.092, 0.035),
            (pos[1], pos[2], 0.064, 0.055),
        ]:
            pts = a[:, None, :] + self.grid * (b - a)[:, None, :]
            proj = ((pts - cam[:, None]) * ray[:, None]).sum(2)
            reach = (length - stop).clamp_min(0.015)
            near = (
                cam[:, None]
                + ray[:, None] * torch.minimum(proj.clamp_min(0), reach)[:, :, None]
            )
            out.append((pts - near).norm(dim=2) - rad)
        return torch.cat(out, 1)

    def loss(self, g, mask):
        d = self.clearance(g)
        bad = relu(0.009 - d)
        return (
            2450 * (bad.amax(1).square() * (0.3 + 0.7 * mask.amax(1))).mean()
            + 650 * bad.square().amax()
        )
