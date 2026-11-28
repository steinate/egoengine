"""Solid outer envelope of a turned glass vessel, in calibrated object coordinates."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from quality import tensor


class Exterior:
    """Outer contour of an upright, axially symmetric decanter, including a sealed mouth."""

    def __init__(self, triangles, up):
        u = np.cross(up, np.eye(3)[np.argmin(abs(up))])
        u /= np.linalg.norm(u)
        self.B = np.stack([u, np.cross(up, u), up], axis=1)
        a = triangles @ self.B
        b = np.roll(a, 1, axis=1)
        self.h = np.linspace(a[..., 2].min() + 0.00002, a[..., 2].max() - 0.00002, 241)
        centers = []
        radii = []
        for z in self.h:
            mask = (a[..., 2] <= z) != (b[..., 2] <= z)
            i, j = a[mask], b[mask]
            section = (i + (j - i) * ((z - i[:, 2]) / (j[:, 2] - i[:, 2]))[:, None])[
                :, :2
            ]
            center = (section.min(0) + section.max(0)) / 2
            radial = np.linalg.norm(section - center, axis=1)
            centers.append(center)
            radii.append(radial.max())
        self.center = np.asarray(centers)
        self.radius = np.asarray(radii)
        self.basis = tensor(self.B)
        self.profile = tensor(np.column_stack((self.center, self.radius)))
        self.dz = self.h[1] - self.h[0]

    def distance(self, local):
        p = local @ self.basis
        t = ((p[..., 2] - self.h[0]) / self.dz).clamp(0, len(self.h) - 1.0001)
        j = t.long()
        f = (t - j)[..., None]
        profile = self.profile[j] * (1 - f) + self.profile[j + 1] * f
        wall = (p[..., :2] - profile[..., :2]).norm(dim=-1) - profile[..., 2]
        return torch.maximum(
            wall, torch.maximum(self.h[0] - p[..., 2], p[..., 2] - self.h[-1])
        )

    def anchors(self, pads):
        p = pads @ self.B
        # Thumb opposes four staggered fingertips on the outside of the narrow waist.
        mid = np.median(
            self.h[
                (self.h > self.h[0] + 0.49 * np.ptp(self.h))
                & (self.h < self.h[0] + 0.70 * np.ptp(self.h))
            ]
        )
        sign = np.sign(p[1, 2] - p[4, 2]) or 1.0
        radii = p[:, :2] - self.center[np.abs(self.h - mid).argmin()]
        thumb = np.arctan2(*radii[0, ::-1])
        fingers = np.unwrap(np.arctan2(radii[1:, 1], radii[1:, 0]))
        order = 1.0 if fingers[-1] > fingers[0] else -1.0
        az = thumb + order * np.deg2rad([0, 139, 160, 180, 202])
        z = mid + sign * np.array([0.003, 0.020, 0.006, -0.008, -0.022])
        c = np.stack([np.interp(z, self.h, self.center[:, i]) for i in (0, 1)], axis=1)
        r = np.interp(z, self.h, self.radius) + 0.0006
        return (
            np.column_stack(
                (c + r[:, None] * np.stack([np.cos(az), np.sin(az)], axis=1), z)
            )
            @ self.B.T
        )


def angles(a, b):
    return np.rad2deg(Rotation.from_matrix(a.swapaxes(-1, -2) @ b).magnitude())
