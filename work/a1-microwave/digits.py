"""Native Worker fingertip FK in wrist coordinates and individually bounded digit DOFs."""

import numpy as np
from replan import euler, axis, D


class Finger:
    def __init__(self, h, pose, mesh, slot, name):
        self.js = [h.idx("R_" + name + str(i)) for i in (1, 2, 3)]
        self.rest = h.rest[self.js, :3, :3]
        self.link = pose[:, self.js][:, :, :3, 3]
        rot = self.rest.transpose(0, 2, 1) @ pose[:, self.js, :3, :3]
        self.thumb = name == "Thumb"
        base = euler(rot[:, 0], "XYZ")
        self.first = base if self.thumb else base[:, [0, 2]]
        self.q = np.column_stack(
            [self.first, euler(rot[:, 1], "ZYX")[:, 0], euler(rot[:, 2], "ZYX")[:, 0]]
        )
        self.lo = (
            np.array(([-52, -65, -52] if self.thumb else [-19, -3]) + [-2, -2]) * D
        )
        self.hi = np.array(([52, 65, 80] if self.thumb else [19, 91]) + [97, 80]) * D
        j = np.argmax(mesh["weight"][slot])
        assert mesh["ids"][slot, j] == self.js[-1] and mesh["weight"][slot, j] > 0.99999
        self.tip = mesh["offset"][slot, j]

    def fk(self, q):
        first = axis(0, q[:, 0])
        if self.thumb:
            first = first @ axis(1, q[:, 1])
        m = np.stack(
            [first @ axis(2, q[:, -3]), axis(2, q[:, -2]), axis(2, q[:, -1])], axis=1
        )
        rot = self.rest[0] @ m[:, 0]
        p = self.link[:, 0].copy()
        for j in (1, 2):
            p = p + (rot @ self.link[:, j, :, None])[:, :, 0]
            rot = rot @ self.rest[j] @ m[:, j]
        return p + rot @ self.tip, m
