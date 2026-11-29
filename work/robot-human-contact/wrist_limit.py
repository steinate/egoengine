"""Coupled palm/forearm bend limit in geometry space, shared across episodes.

The cone is a conservative demonstration policy, not a medical ROM estimate.
It measures native palm landmarks rather than summing asset Euler channels.
"""

import numpy as np
import mink
import mujoco

from joint_policy import POLICY

PALM_BEND_DEGREES = float(POLICY["palm_forearm_bend_max"])
PALM_POSTURE_COST = 2.0


def palm_axis(rest, parents, names, side):
    from geometry import fk

    g = fk(rest[None], parents, np.eye(4))[0]
    w = names.index(side + "_Hand")
    ids = [names.index(side + "_" + d + "1") for d in ("Index", "Mid", "Ring", "Pinky")]
    axis = g[w, :3, :3].T @ (g[ids, :3, 3].mean(0) - g[w, :3, 3])
    return axis / np.linalg.norm(axis)


def specifications(model):
    result = []
    for i in range(model.nsite):
        name = model.site(i).name
        if not name.endswith("palm_axis_tip"):
            continue
        prefix = name[: -len("palm_axis_tip")]
        palm = model.site(i).pos.copy()
        forearm = model.site(prefix + "forearm_axis_tip").pos.copy()
        result.append(
            dict(
                hand=prefix + "hand",
                forearm=prefix + "forearm",
                palm_axis=palm / np.linalg.norm(palm),
                forearm_axis=forearm / np.linalg.norm(forearm),
            )
        )
    return result


def native_angles(global_pose, names, side):
    w, e = [names.index(side + "_" + s) for s in ("Hand", "Forearm")]
    ids = [names.index(side + "_" + d + "1") for d in ("Index", "Mid", "Ring", "Pinky")]
    a = global_pose[:, w, :3, 3] - global_pose[:, e, :3, 3]
    b = global_pose[:, ids][:, :, :3, 3].mean(1) - global_pose[:, w, :3, 3]
    a /= np.linalg.norm(a, axis=1)[:, None]
    b /= np.linalg.norm(b, axis=1)[:, None]
    return np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1)))


class PalmBendLimit(mink.Limit):
    def __init__(self, model):
        self.model = model
        self.specs = specifications(model)
        if not self.specs:
            raise ValueError("Missing native palm/forearm landmarks; regenerate model")

    def compute_qp_inequalities(self, configuration, dt):
        rows, h = [], []
        for spec in self.specs:
            f, w = [self.model.body(spec[k]).id for k in ("forearm", "hand")]
            a = configuration.data.xmat[f].reshape(3, 3) @ spec["forearm_axis"]
            b = configuration.data.xmat[w].reshape(3, 3) @ spec["palm_axis"]
            ja, jb = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, configuration.data, None, ja, f)
            mujoco.mj_jacBody(self.model, configuration.data, None, jb, w)
            grad = np.cross(a, b) @ (ja - jb)
            margin = a @ b - np.cos(np.deg2rad(PALM_BEND_DEGREES))
            rows.append(-grad)
            h.append(margin if margin >= 0 else 0.2 * margin)
        return mink.Constraint(G=np.array(rows), h=np.array(h))
