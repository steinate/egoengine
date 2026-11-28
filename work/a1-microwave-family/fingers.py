import numpy as np
from replan import euler, axis, D


class Finger:
    def __init__(self, h, pose, mesh, slot, side, dense=False):
        name = ("Thumb", "Index", "Mid", "Ring", "Pinky")[slot]
        sign = 1 if side == "R" else -1
        self.js = [h.idx(side + "_" + name + str(n)) for n in (1, 2, 3)]
        self.rest = h.rest[self.js, :3, :3]
        self.link = pose[:, self.js][:, :, :3, 3]
        m = self.rest.transpose(0, 2, 1) @ pose[:, self.js, :3, :3]
        self.thumb = name == "Thumb"
        r = euler(m[:, 0], "XYZ")
        self.q = np.column_stack(
            [
                r if self.thumb else r[:, [0, 2]],
                euler(m[:, 1], "ZYX")[:, 0],
                euler(m[:, 2], "ZYX")[:, 0],
            ]
        )
        signs = np.array(([1, sign, sign] if self.thumb else [1, sign]) + [sign, sign])
        lo = np.array(([-52, -65, -52] if self.thumb else [-19, -3]) + [-2, -2]) * D
        hi = np.array(([52, 65, 80] if self.thumb else [19, 91]) + [97, 80]) * D
        self.lo = np.minimum(lo * signs, hi * signs)
        self.hi = np.maximum(lo * signs, hi * signs)
        j = np.argmax(mesh["weight"][slot])
        assert mesh["ids"][slot, j] == self.js[-1] and mesh["weight"][slot, j] > 0.9999
        self.tip = mesh["offset"][slot, j]
        self.probes = []
        for joint in self.js:
            ids = np.flatnonzero(mesh["dom"] == joint)
            w = mesh["weight"][ids]
            p = mesh["offset"][ids, w.argmax(1)]
            selected = np.unique(np.r_[p.argmin(0), p.argmax(0)])
            if dense:
                directions = np.array(
                    [
                        [i, j, k]
                        for i in (-1, 0, 1)
                        for j in (-1, 0, 1)
                        for k in (-1, 0, 1)
                        if i or j or k
                    ]
                )
                selected = np.unique(np.r_[selected, (p @ directions.T).argmax(0)])
            self.probes.append(p[selected])

    def fk(self, q):
        rot = axis(0, q[:, 0])
        if self.thumb:
            rot = rot @ axis(1, q[:, 1])
        mats = np.stack(
            [rot @ axis(2, q[:, -3]), axis(2, q[:, -2]), axis(2, q[:, -1])], 1
        )
        r = self.rest[0] @ mats[:, 0]
        p = self.link[:, 0]
        skin = []
        for a in range(3):
            if a:
                p = p + (r @ self.link[:, a, :, None])[:, :, 0]
                r = r @ self.rest[a] @ mats[:, a]
            skin.append(p[:, None] + self.probes[a] @ r.transpose(0, 2, 1))
        return p + r @ self.tip, mats, np.concatenate(skin, axis=1)
