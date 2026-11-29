"""Differentiable native-finger core repulsion; full mesh checks remain required.

Capsule sizes come only from the avatar's rest skin, never task/episode labels.
They protect finger interiors during fitting, instead of only rejecting a
crossed hand after optimization. They are not a certificate of mesh clearance.
"""

import numpy as np
import torch
from geometry import fk


def capsule_penetration(starts, ends, radii, pairs):
    a, b = pairs[:, 0], pairs[:, 1]
    alpha = torch.linspace(0.1, 0.9, 5, device=starts.device, dtype=starts.dtype)

    def distance(i, j):
        points = starts[:, i, None] + alpha[None, None, :, None] * (
            ends[:, i, None] - starts[:, i, None]
        )
        delta = ends[:, j] - starts[:, j]
        t = ((points - starts[:, j, None]) * delta[:, :, None]).sum(-1)
        t = (t / delta.square().sum(-1)[:, :, None].clamp_min(1e-12)).clamp(0, 1)
        nearest = starts[:, j, None] + t[..., None] * delta[:, :, None]
        return torch.sqrt((points - nearest).square().sum(-1) + 1e-12).amin(-1)

    d = torch.minimum(distance(a, b), distance(b, a))
    return radii[a] + radii[b] - d


class FingerCollision:
    def __init__(self, rig, skin, side, device):
        names = [n.split("/")[-1] for n in rig["names"]]
        self.chains = [
            [names.index(side + "_" + d + str(j)) for j in (1, 2, 3)]
            for d in ("Thumb", "Index", "Mid", "Ring", "Pinky")
        ]
        G = fk(rig["rest"][None], rig["parents"], np.eye(4))[0]
        G = np.linalg.inv(G[names.index(side + "_Hand")]) @ G
        vertices = skin.points(G) * 0.001
        self.tip_ids = []
        radii = []
        for digit, chain in enumerate(self.chains):
            ids = skin.tip[digit]
            distance = np.linalg.norm(vertices[ids] - G[chain[-1], :3, 3], axis=1)
            tip = ids[np.argsort(distance)[-max(4, len(ids) // 5) :]]
            self.tip_ids.append(torch.as_tensor(tip, device=device))
            points = np.vstack([G[chain, :3, 3], vertices[tip].mean(0)])
            cloud = vertices[skin.digit[digit]]
            for start, end in zip(points[:-1], points[1:]):
                axis = end - start
                t = (cloud - start) @ axis / max(axis @ axis, 1e-12)
                radial = np.linalg.norm(cloud - start - t[:, None] * axis, axis=1)
                inside = radial[(t > 0.2) & (t < 0.8)]
                # Interior core, not the maximum skin envelope; avoids forcing
                # apart naturally adjacent finger bases or intentional pad contact.
                radius = np.percentile(inside, 50) if len(inside) else 0.004
                radii.append(float(np.clip(radius, 0.003, 0.008)))
        self.radii = torch.tensor(radii, device=device, dtype=torch.float32)
        self.pairs = torch.tensor(
            [(i, j) for i in range(15) for j in range(i + 1, 15) if i // 3 != j // 3],
            device=device,
        )

    def penalty(self, vertices, transforms):
        starts, ends = [], []
        for chain, ids in zip(self.chains, self.tip_ids):
            points = [transforms[j][:, :3, 3] for j in chain]
            points.append(vertices[:, ids].mean(1))
            starts.extend(points[:-1])
            ends.extend(points[1:])
        depth = capsule_penetration(
            torch.stack(starts, 1), torch.stack(ends, 1), self.radii, self.pairs
        )
        # One millimetre proxy slack accommodates an ellipsoidal skin envelope.
        depth = torch.relu(depth - 0.001) * 1000
        return depth.square().mean(1) + depth.square().amax(1)


def selftest():
    starts = torch.tensor([[[0.0, 0, 0], [0.008, 0, 0]]], requires_grad=True)
    ends = starts + torch.tensor([0.0, 0, 0.04])
    pairs = torch.tensor([[0, 1]])
    r = torch.tensor([0.005, 0.005])
    d = capsule_penetration(starts, ends, r, pairs)
    assert torch.allclose(d, torch.tensor([[0.002]]), atol=1e-6)
    d.sum().backward()
    assert torch.isfinite(starts.grad).all() and starts.grad.abs().sum() > 0
    moved = starts.detach().clone()
    moved[:, 1, 0] = 0.025
    assert (
        capsule_penetration(
            moved, moved + torch.tensor([0.0, 0, 0.04]), r, pairs
        ).item()
        < 0
    )
    print("Finger capsule separation/penetration/gradient: PASS")


if __name__ == "__main__":
    selftest()
