"""Independent native-bone limits; never trusts optimizer parameter reports."""

import numpy as np
from scipy.spatial.transform import Rotation
from joint_policy import POLICY, POLICY_SHA256
from thumb_model import axes as thumb_axes


def review(local, global_pose, rig, skins, active_sides):
    names = [s.split("/")[-1] for s in rig["names"]]
    result = dict(policy_sha256=POLICY_SHA256, sides={}, passed=True)
    for side in "LR":
        checks = {}

        def bounded(name, values, bounds):
            lo, hi = bounds
            values = np.asarray(values)
            bad = np.flatnonzero((values < lo - 0.1) | (values > hi + 0.1))
            checks[name] = dict(
                min_deg=float(values.min()),
                max_deg=float(values.max()),
                bounds_deg=list(bounds),
                failed_frames=bad.tolist(),
            )

        u, e, w = [names.index(side + "_" + s) for s in ("Upperarm", "Forearm", "Hand")]
        a = global_pose[:, e, :3, 3] - global_pose[:, u, :3, 3]
        b = global_pose[:, w, :3, 3] - global_pose[:, e, :3, 3]
        cos = (a * b).sum(-1) / (
            np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        )
        bounded(
            "elbow_geometric",
            np.rad2deg(np.arccos(np.clip(cos, -1, 1))),
            POLICY[
                (
                    "active_elbow_geometric"
                    if side in active_sides
                    else "inactive_elbow_geometric"
                )
            ],
        )
        rel = rig["rest"][w, :3, :3].T @ local[:, w, :3, :3]
        bounded(
            "wrist_flex",
            np.rad2deg(np.arctan2(-rel[:, 0, 1], rel[:, 1, 1])),
            POLICY["wrist_flex"],
        )
        bounded(
            "wrist_dev",
            np.rad2deg(np.arcsin(np.clip(rel[:, 2, 1], -1, 1))),
            POLICY["wrist_dev"],
        )
        # Rest-neutral forearm axial twist: the elbow hinge is about local X,
        # orthogonal to the longitudinal bone. Remove its swing using a signed
        # swing/twist decomposition of the complete native elbow rotation.
        rel_e = rig["rest"][e, :3, :3].T @ local[:, e, :3, :3]
        quat = Rotation.from_matrix(rel_e).as_quat()
        axis = rig["rest"][w, :3, 3].copy()
        axis /= np.linalg.norm(axis)
        twist = np.rad2deg(2 * np.arctan2(quat[:, :3] @ axis, quat[:, 3]))
        twist = (twist + 180) % 360 - 180
        bounded("forearm_roll", twist, POLICY["forearm_roll"])
        hinge_axes = thumb_axes(rig, skins[side], side)
        digit_angles = []
        for d, digit in enumerate(("Thumb", "Index", "Mid", "Ring", "Pinky")):
            angles = []
            for k in range(3):
                j = names.index(side + "_" + digit + str(k + 1))
                rv = Rotation.from_matrix(
                    rig["rest"][j, :3, :3].T @ local[:, j, :3, :3]
                ).as_rotvec()
                if d == 0 and k == 0:
                    bounded(
                        "thumb_cmc_norm",
                        np.rad2deg(np.linalg.norm(rv, axis=-1)),
                        [0, POLICY["thumb_cmc_rotvec_norm_max"]],
                    )
                    continue
                axis = (
                    hinge_axes[k]
                    if d == 0
                    else np.array([0, 0, -1 if side == "L" else 1])
                )
                angle = rv @ axis
                off = rv - angle[:, None] * axis
                bounds = (
                    POLICY["thumb_mcp" if k == 1 else "thumb_ip"]
                    if d == 0
                    else (
                        [0, POLICY["finger_mcp_max"][d - 1]]
                        if k == 0
                        else POLICY["finger_pip" if k == 1 else "finger_dip"]
                    )
                )
                bounded(digit + str(k + 1), np.rad2deg(angle), bounds)
                bounded(
                    digit + str(k + 1) + "_offaxis",
                    np.rad2deg(np.linalg.norm(off, axis=-1)),
                    [0, 0.1],
                )
                angles.append(angle)
            if d:
                digit_angles.append(np.stack(angles, axis=-1))
        spread = np.ptp(np.stack(digit_angles, axis=1), axis=1).max(-1)
        bounded("four_finger_spread", np.rad2deg(spread), [0, 0.1])
        result["sides"][side] = checks
        result["passed"] &= all(not row["failed_frames"] for row in checks.values())
    return result
