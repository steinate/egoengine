"""Raise the fingers over the near lateral corner during approach and place a fixed thumb-side camera."""

import json
from pathlib import Path
import numpy as np
import torch
from continuous import tensor, ease, rotation, unit
from thumb_lift import KEY, HERE, OLD, setup, Hand, Human


def run():
    source = HERE / (KEY + "-thumb-clear")
    w = dict(np.load(source / "worker.npz"))
    _, info, parts, _, _, _, lid = setup()
    h = Hand(Human(), "R", w["local"], w["world_transform"])
    base = h.local
    # A small shoulder/elbow correction clears the side corner before arrival at the free edge.
    # Target a bell-shaped normal lift; keep the wrist and individual finger rotations intact.
    frames = np.arange(59, 112)
    phase = ease((frames - 59) / 20) * ease((111 - frames) / 18)
    x = h.vertices(base[frames])[:, h.tips].detach()
    target = tensor(
        phase[:, None, None]
        * (lid.mat[frames, :3, :3] @ lid.basis[:, 2])[:, None, :]
        * 0.015
    )
    joints = h.arm[:3]
    v = torch.zeros((len(frames), 3, 3), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.006)
    for i in range(130):
        y = base[frames].clone()
        delta = v * tensor(phase)[:, None, None]
        y[:, joints, :3, :3] = base[frames][:, joints, :3, :3] @ rotation(delta)
        p = h.vertices(y)[:, h.tips]
        loss = (
            (((p - x - target) * 100) ** 2).mean()
            + 1.7 * delta.square().mean()
            + 10 * (v[1:] - v[:-1]).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    w["local"][frames] = y.detach().cpu().numpy()
    out = HERE / (KEY + "-thumb-entry")
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "worker.npz", **w)
    (out / "retarget.json").write_text(json.dumps(info))
    oldside = Path(str(OLD) + "-side")
    side = Path(str(out) + "-side")
    side.mkdir(exist_ok=True)
    w["ego"] = np.load(oldside / "worker.npz")["ego"]
    np.savez_compressed(side / "worker.npz", **w)
    (side / "retarget.json").write_bytes((oldside / "retarget.json").read_bytes())
    # Look from the thumb side of the hinge, just below the lid plane.
    m = lid.mat[229]
    target = m[:3, :3] @ lid.origin + m[:3, 3]
    direction = unit(m[:3, :3] @ lid.basis @ np.array([-0.88, 0.46, -0.16]))
    right = unit(np.cross([0, 0, 1], direction))
    up = np.cross(direction, right)
    mat = np.eye(4)
    mat[:3, :3] = np.stack([right, up, direction], axis=1)
    mat[:3, 3] = target + 0.44 * direction
    w["ego"] = mat
    detail = HERE / (KEY + "-thumb-detail")
    detail.mkdir(exist_ok=True)
    np.savez_compressed(detail / "worker.npz", **w)
    info["ego_focal_mm"] = 40.0
    (detail / "retarget.json").write_text(json.dumps(info))


if __name__ == "__main__":
    run()
