"""Scene-surface constraints on native hand samples in the official Mink QP.

ContactOpt fits a grasp in object coordinates. This adapter also constrains the
moving hand during approach and release, when a wrist sphere is insufficient.
It is a sampled linearization; full native-skin verification is still required.
"""

import numpy as np
from visual_policy import PROFILE
import mink
import mujoco
from geometry import field_data


class HandSurfaceLimit(mink.Limit):
    def __init__(self, model, samples, fields, supports):
        self.model = model
        self.samples = samples
        self.field_paths = list(fields)
        self.fields = [field_data(path) for path in fields]
        self.supports = [np.asarray(s["bounds"]) for s in supports]
        self.frame = 0
        self.minimum = -PROFILE["solver_penetration_mm"] / 1000
        self.activation = 0.02

    @staticmethod
    def box_distance(points, bounds):
        lo, hi = bounds
        q = np.abs(points - (lo + hi) / 2) - (hi - lo) / 2
        return np.linalg.norm(q.clip(0), axis=1) + q.max(1).clip(max=0)

    def compute_qp_inequalities(self, configuration, dt):
        rows, offsets = [], []
        eps = 0.0005
        for body, local in self.samples.items():
            body_id = self.model.body(body).id
            R = configuration.data.xmat[body_id].reshape(3, 3)
            origin = configuration.data.xpos[body_id]
            points = local[self.frame] @ R.T + origin
            jp = np.zeros((3, self.model.nv))
            jr = np.zeros_like(jp)
            mujoco.mj_jacBody(self.model, configuration.data, jp, jr, body_id)
            distances = []
            for transforms, sdf in self.fields:
                T = transforms[self.frame]

                def distance(x, T=T, sdf=sdf):
                    return sdf(((x - T[:3, 3]) @ T[:3, :3]) * 1000) * 0.001

                distances.append(distance)
            for bounds in self.supports:
                distances.append(lambda x, bounds=bounds: self.box_distance(x, bounds))
            for distance in distances:
                d = distance(points)
                ids = np.flatnonzero(d < self.activation)
                if not len(ids):
                    continue
                ids = ids[np.argsort(d[ids])[:16]]
                chosen = points[ids]
                normal = np.stack(
                    [
                        (
                            distance(chosen + np.eye(3)[k] * eps)
                            - distance(chosen - np.eye(3)[k] * eps)
                        )
                        / (2 * eps)
                        for k in range(3)
                    ],
                    1,
                )
                J = normal @ jp + np.cross(chosen - origin, normal) @ jr
                h = d[ids] - self.minimum
                h = np.where(h < 0, 0.2 * h, h)
                rows.append(-J)
                offsets.append(h)
        if not rows:
            return mink.Constraint()
        return mink.Constraint(G=np.concatenate(rows), h=np.concatenate(offsets))
