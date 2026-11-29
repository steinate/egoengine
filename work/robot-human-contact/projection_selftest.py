"""Test native pose recovery/equivariance, not a trained-grasp quality test."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from geometry import Skin, fk
from prior_to_worker import project, condition_on_robot_patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--skin-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rig = np.load(args.rig)
    names = [n.split("/")[-1] for n in rig["names"]]
    parents, rest = rig["parents"], rig["rest"]
    ids = [
        [13, 14, 15, 16],
        [1, 2, 3, 17],
        [4, 5, 6, 18],
        [10, 11, 12, 19],
        [7, 8, 9, 20],
    ]
    records = []
    for side in "LR":
        skin = Skin(args.skin_directory / f"skin-{side}.npz", rig, side)
        wrist = names.index(side + "_Hand")
        g = fk(rest[None], parents, np.eye(4))[0]
        g = np.linalg.inv(g[wrist]) @ g
        q = np.r_[np.tile([0.1, -0.1, 0.2], 3), [0.3, 0.4, 0.2]]
        chains = [
            [names.index(side + "_" + d + str(j)) for j in (1, 2, 3)]
            for d in ("Thumb", "Index", "Mid", "Ring", "Pinky")
        ]
        for digit, chain in enumerate(chains):
            for k, j in enumerate(chain):
                local = rest[j].copy()
                rv = (
                    q[3 * k : 3 * k + 3]
                    if digit == 0
                    else [0, 0, (-1 if side == "L" else 1) * q[9 + k]]
                )
                local[:3, :3] = rest[j, :3, :3] @ Rotation.from_rotvec(rv).as_matrix()
                g[j] = g[parents[j]] @ local
        vertices = skin.points(g) * 0.001
        points = np.zeros((21, 3))
        for d, chain in enumerate(chains):
            points[ids[d]] = np.vstack([g[chain, :3, 3], vertices[skin.tip[d]].mean(0)])
        targets = points[[16, 17]].copy()
        baseline = project(rig, skin, side, {"joints": points[None]}, targets, count=1)
        if baseline["bone_direction_rmse"][0] > 0.01:
            raise AssertionError((side, baseline["bone_direction_rmse"]))
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_rotvec([0.6, -0.7, 0.2]).as_matrix()
        transform[:3, 3] = [0.3, -0.2, 0.8]
        moved = points @ transform[:3, :3].T + transform[:3, 3]
        projected = project(
            rig, skin, side, {"joints": moved[None]}, moved[[16, 17]], count=1
        )
        error = float(abs(projected["H"][0] - transform @ baseline["H"][0]).max())
        parameter_error = float(
            abs(projected["parameters"] - baseline["parameters"]).max()
        )
        assert error < 1e-8 and parameter_error < 1e-4, (side, error, parameter_error)
        # Patch conditioning must preserve learned joint parameters and native
        # scale, including the antiparallel-axis case, in any world coordinates.
        for reverse in (False, True):
            trial = dict(baseline)
            trial["targets"] = baseline["native_tips"][
                :, :: -1 if reverse else 1
            ].copy() + [0.03, -0.02, 0.01]
            conditioned = condition_on_robot_patch(trial)
            relocated = dict(trial)
            relocated["H"] = transform @ trial["H"]
            for key in ("targets", "native_tips"):
                relocated[key] = trial[key] @ transform[:3, :3].T + transform[:3, 3]
            moved_conditioned = condition_on_robot_patch(relocated)
            assert np.allclose(
                moved_conditioned["H"], transform @ conditioned["H"], atol=1e-8
            )
            assert np.array_equal(
                conditioned["parameters"], np.concatenate([trial["parameters"]] * 2)
            )
            assert np.allclose(
                conditioned["native_tips"][1].mean(0), trial["targets"][0].mean(0)
            )
            assert np.allclose(
                np.linalg.norm(np.diff(conditioned["native_tips"], axis=1), axis=2),
                np.linalg.norm(np.diff(trial["native_tips"], axis=1), axis=2),
            )
        records.append(
            dict(
                side=side,
                direction_rmse=baseline["bone_direction_rmse"][0],
                rigid_transform_error=error,
                parameter_error=parameter_error,
            )
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(
        json.dumps(dict(tests=records, task_success=False), indent=2)
    )
    print(args.output.read_text())


if __name__ == "__main__":
    main()
