"""Morphology-only MANO → Worker pose projection; no task/episode branches."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from geometry import fk
from joint_policy import POLICY
from thumb_model import axes as thumb_axes, project as project_thumb


def project(rig, skin, side, prior, targets, count=16):
    hinge_axes = thumb_axes(rig, skin, side)
    names = [s.split("/")[-1] for s in rig["names"]]
    rest, parents = rig["rest"], rig["parents"]
    w = names.index(side + "_Hand")
    joints = [
        [names.index(side + "_" + d + str(i)) for i in (1, 2, 3)]
        for d in ("Thumb", "Index", "Mid", "Ring", "Pinky")
    ]
    G = fk(rest[None], parents, np.eye(4))[0]
    rel = np.linalg.inv(G[w]) @ G
    # Official MANO ordering, including return_tips=True extra vertices.
    mano_ids = [
        [13, 14, 15, 16],
        [1, 2, 3, 17],
        [4, 5, 6, 18],
        [10, 11, 12, 19],
        [7, 8, 9, 20],
    ]
    tips = prior["joints"][:, [16, 17]]
    direct = np.linalg.norm(tips - targets[None], axis=-1).max(1)
    swapped = np.linalg.norm(tips - targets[None, ::-1], axis=-1).max(1)
    ranks = np.argsort(np.minimum(direct, swapped))[:count]
    native_palm = rel[np.array(joints)[:, 0], :3, 3]
    native_palm /= np.linalg.norm(native_palm, axis=1, keepdims=True)
    sign = -1 if side == "L" else 1
    all_H, all_q, all_targets, source_ids, errors = [], [], [], [], []
    native_tips = []
    for i in ranks:
        positions = prior["joints"][i]
        dirs = positions[np.array(mano_ids)[:, 0]] - positions[0]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        R = Rotation.align_vectors(dirs, native_palm)[0].as_matrix()
        H = np.eye(4)
        H[:3, :3], H[:3, 3] = R, positions[0]
        desired = positions[np.array(mano_ids)]
        desired_dirs = np.diff(desired, axis=1)
        desired_dirs /= np.linalg.norm(desired_dirs, axis=-1, keepdims=True)

        def forward(q, return_points=False):
            thumb_q = project_thumb(q[:9], hinge_axes)
            g = rel.copy()
            g[w] = H
            for finger, chain in enumerate(joints):
                for k, j in enumerate(chain):
                    M = rest[j].copy()
                    rotvec = (
                        thumb_q[k * 3 : k * 3 + 3]
                        if finger == 0
                        else np.array([0, 0, sign * q[9 + k]])
                    )
                    M[:3, :3] = (
                        rest[j, :3, :3] @ Rotation.from_rotvec(rotvec).as_matrix()
                    )
                    g[j] = g[parents[j]] @ M
            for j in skin.bones:
                if j not in np.array(joints).ravel() and j != w:
                    g[j] = H @ rel[j]
            v = skin.points(g) * 0.001
            points = np.array(
                [
                    np.vstack([g[chain, :3, 3], v[skin.tip[d]].mean(0)])
                    for d, chain in enumerate(joints)
                ]
            )
            if return_points:
                return points
            dirs = np.diff(points, axis=1)
            return dirs / np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-9)

        def residual(q):
            return np.r_[(forward(q) - desired_dirs).ravel(), 0.03 * q[:9]]

        thumb = np.repeat(
            np.deg2rad(
                [
                    POLICY["thumb_cmc_rotvec_norm_max"],
                    max(map(abs, POLICY["thumb_mcp"])),
                    max(map(abs, POLICY["thumb_ip"])),
                ]
            ),
            3,
        )
        lower = np.r_[-thumb, [0, 0, 0]]
        upper = np.r_[thumb, np.deg2rad(POLICY["four_finger_shared_max"])]
        result = least_squares(
            residual,
            np.r_[np.zeros(9), [0.3, 0.4, 0.2]],
            bounds=(lower, upper),
            max_nfev=80,
        )
        q = result.x
        q[:9] = project_thumb(q[:9], hinge_axes)
        all_H.append(H)
        all_q.append(q)
        all_targets.append(targets if direct[i] <= swapped[i] else targets[::-1])
        source_ids.append(int(i))
        errors.append(float(np.sqrt(np.mean((forward(q) - desired_dirs) ** 2))))
        native_tips.append(forward(q, return_points=True)[:2, -1])
    return dict(
        H=np.array(all_H),
        parameters=np.array(all_q),
        targets=np.array(all_targets),
        source_candidate_ids=source_ids,
        bone_direction_rmse=errors,
        native_tips=np.asarray(native_tips),
    )


def condition_on_robot_patch(projected):
    """Add a rigid patch-aligned seed without changing the learned finger pose.

    Keep original seeds too. No scaling, task IDs or episode offsets: align the
    native opposed-pad axis and midpoint to the robot patch, then let the common
    skin/contact optimizer reject collisions and adapt the bounded fingers.
    """
    aligned, aligned_tips = [], []
    for H, points, targets in zip(
        projected["H"], projected["native_tips"], projected["targets"]
    ):
        u, v = points[1] - points[0], targets[1] - targets[0]
        if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-6:
            raise ValueError("Degenerate opposed contact pair")
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        c = np.clip(u @ v, -1, 1)
        if c < -1 + 1e-7:
            axis = H[:3, 0] - u * (u @ H[:3, 0])
            if np.linalg.norm(axis) < 1e-6:
                axis = H[:3, 1] - u * (u @ H[:3, 1])
            axis /= np.linalg.norm(axis)
            R = 2 * np.outer(axis, axis) - np.eye(3)
        else:
            x, y, z = np.cross(u, v)
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            R = np.eye(3) + K + K @ K / (1 + c)
        corrected = H.copy()
        corrected[:3, :3] = R @ H[:3, :3]
        corrected[:3, 3] = targets.mean(0) + R @ (H[:3, 3] - points.mean(0))
        aligned.append(corrected)
        aligned_tips.append(targets.mean(0) + (points - points.mean(0)) @ R.T)
    result = {
        k: (list(v) + list(v) if isinstance(v, list) else np.concatenate([v, v]))
        for k, v in projected.items()
    }
    result["H"][len(aligned) :] = aligned
    result["native_tips"][len(aligned) :] = aligned_tips
    result["seed_kinds"] = ["learned_projection"] * len(aligned) + [
        "native_pair_aligned"
    ] * len(aligned)
    return result
