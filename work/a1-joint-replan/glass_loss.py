"""Register opposed original neck patches and the worst skin-to-glass clearance witnesses."""

import numpy as np, torch
from torch.nn.functional import relu
from vessel_geometry import Exterior
from quality import tensor, HERE


class Glass:
    def __init__(self, arm, reference, key):
        shape = HERE / key / "objects/decanter"
        tr = np.load(shape / "field.npz")["T"]
        self.T = tensor(tr)
        tri = np.load(shape / "tri.npz")["tri"]
        self.ext = Exterior(tri, tr[0, 2, :3])
        self.n = len(tr)
        self.tr = tr
        self.digits = [
            np.flatnonzero(np.isin(arm.dom, arm.js[4 + 3 * j : 7 + 3 * j]))
            for j in range(5)
        ]
        self.reference = reference
        self.arm = arm
        self.bind(arm, None)

    def dist(self, p, i):
        return self.ext.distance((p - self.T[i, None, :3, 3]) @ self.T[i, :3, :3])

    def bind(self, arm, q):
        chosen = []
        targets = []
        cols = set(range(5))
        with torch.no_grad():
            for frames in np.array_split(np.arange(self.n), 22):
                orig, _ = self.reference.vertices(frames)
                now, _ = arm.vertices(frames, q=None if q is None else q[frames])
                gap = self.dist(orig, frames)
                ng = self.dist(now, frames)
                cols.update(
                    torch.topk(-ng, 6, 1).indices.unique().cpu().numpy().tolist()
                )
                chosen_f = []
                for ids in self.digits:
                    part = abs(gap[:, ids])
                    ind = part.argmin(1).cpu().numpy()
                    chosen_f.append(ids[ind])
                ix = np.stack(chosen_f, 1)
                cols.update(ix.flatten().tolist())
                chosen.append(ix)
                targets.append(orig[torch.arange(len(frames))[:, None], ix].detach())
        self.cols = np.array(sorted(cols))
        self.cf = arm.coeff[:, self.cols].contiguous()
        self.idx = np.searchsorted(self.cols, np.concatenate(chosen))
        self.tar = torch.cat(targets, 0)

    def loss(self, p, mask):
        frames = np.arange(len(p))
        gap = self.dist(p, frames)
        wrong = relu(-0.00050 - gap)
        dist = (p[frames[:, None], self.idx] - self.tar).norm(dim=-1)
        return (
            4200 * wrong.amax(1).square().mean()
            + 4500 * wrong.square().amax()
            + 3400 * (relu(dist - 0.0006).square() * mask).mean()
            + 240 * relu(dist * mask - 0.003).square().amax()
        )
