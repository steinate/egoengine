"""Legacy native-thumb hinge calibration, independent of object/episode.

Adapted from a1-all-anatomy/thumb_constraints.py and
 a1-conveyor-grip/geometry.py:pad_geometry. CMC retains 3 bounded directions;
MCP/IP have one calibrated flexion axis each, not free three-axis ball joints.
"""

import numpy as np
from geometry import fk
from joint_policy import POLICY


def axes(rig, skin, side):
    names = [n.split("/")[-1] for n in rig["names"]]
    ids = [names.index(side + "_Thumb" + str(j)) for j in (1, 2, 3)]
    g = fk(rig["rest"][None], rig["parents"], np.eye(4))[0]
    station = np.linalg.inv(g[names.index(side + "_Hand")]) @ g
    v = skin.points(station)
    center = v[skin.tip[0]].mean(0)
    toward = v[skin.tip[1]].mean(0) - center
    toward /= np.linalg.norm(toward)
    cloud = v[skin.tip[0]]
    projection = (cloud - center) @ toward
    volar = cloud[projection > np.percentile(projection, 35)].mean(0) - center
    out = []
    for j in ids:
        r = station[j, :3, :3]
        longitudinal = r[:, 1]
        normal = volar - longitudinal * (volar @ longitudinal)
        axis = np.cross(longitudinal, normal)
        if np.linalg.norm(axis) < 1e-8:
            raise ValueError("Degenerate thumb flexion axis")
        out.append(r.T @ (axis / np.linalg.norm(axis)))
    return np.array(out)


def project(values, hinge_axes):
    x = np.asarray(values).copy().reshape(*np.shape(values)[:-1], 3, 3)
    cap = np.deg2rad(POLICY["thumb_cmc_rotvec_norm_max"])
    x[..., 0, :] *= np.minimum(
        1, cap / np.maximum(np.linalg.norm(x[..., 0, :], axis=-1), 1e-10)
    )[..., None]
    for k, key in [(1, "thumb_mcp"), (2, "thumb_ip")]:
        theta = np.sum(x[..., k, :] * hinge_axes[k], axis=-1)
        theta = np.clip(theta, *np.deg2rad(POLICY[key]))
        x[..., k, :] = theta[..., None] * hinge_axes[k]
    return x.reshape(np.shape(values))


def project_torch(values, hinge_axes):
    import torch

    x = values.reshape(*values.shape[:-1], 3, 3)
    axes_t = torch.as_tensor(hinge_axes, device=x.device, dtype=x.dtype)
    cmc = x[..., 0, :]
    cap = np.deg2rad(POLICY["thumb_cmc_rotvec_norm_max"])
    out = [
        cmc
        * torch.clamp(
            cap / torch.linalg.vector_norm(cmc, dim=-1).clamp_min(1e-10), max=1
        )[..., None]
    ]
    for k, key in [(1, "thumb_mcp"), (2, "thumb_ip")]:
        theta = (x[..., k, :] * axes_t[k]).sum(-1)
        theta = torch.clamp(theta, *np.deg2rad(POLICY[key]))
        out.append(theta[..., None] * axes_t[k])
    return torch.stack(out, dim=-2).reshape(values.shape)
