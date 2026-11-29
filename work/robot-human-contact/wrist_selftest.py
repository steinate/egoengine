"""Real Worker bilateral FK, cone-Jacobian and bounded-QP regression."""

import argparse
import json
from pathlib import Path
import numpy as np
import mink
from scipy.spatial.transform import Rotation
from geometry import fk
from worker_model import build_model, native_pose, distribute_forearm_roll
from wrist_limit import PalmBendLimit, native_angles, PALM_BEND_DEGREES
from solve_motion import RULE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rig", type=Path, required=True)
    a = p.parse_args()
    rig = np.load(a.rig)
    names = [s.split("/")[-1] for s in rig["names"]]
    parents = rig["parents"]
    base = rig["rest"].copy()
    world = np.eye(4)
    g = fk(base[None], parents, world)[0]
    for s in "LR":
        u, e = [names.index(s + "_" + d) for d in ("Upperarm", "Forearm")]
        direction = g[e, :3, 3] - g[u, :3, 3]
        direction /= np.linalg.norm(direction)
        turn = Rotation.align_vectors([[0, 0, -1]], direction[None])[0].as_matrix()
        base[u, :3, :3] = g[parents[u], :3, :3].T @ turn @ g[u, :3, :3]
    rng = np.random.default_rng(42)
    result = {}
    for side in "LR":
        model, q0, _, _ = build_model(
            rig["rest"],
            base,
            parents,
            names,
            world,
            np.zeros((2, 3)),
            dict(
                support_bounds=[[-1, -1, -3], [1, 1, -2]],
                head_camera_position=[5, 5, 5],
            ),
            RULE,
            side,
        )
        c = mink.Configuration(model, q=q0)
        cone = PalmBendLimit(model)

        def margin(q):
            c.update(q)
            # At feasible poses h is precisely cosine margin; avoid recovery scaling.
            pose = native_pose(c, base, parents, names, world, side)
            angle = native_angles(fk(pose[None], parents, world), names, side)[0]
            return np.cos(np.deg2rad(angle)) - np.cos(np.deg2rad(PALM_BEND_DEGREES))

        errors = []
        for q in rng.uniform(
            model.jnt_range[:, 0], model.jnt_range[:, 1], (40, model.nq)
        ):
            c.update(q)
            analytic = -cone.compute_qp_inequalities(c, 0.02).G[0]
            eps = 1e-6
            finite = np.array(
                [
                    (
                        margin(q + np.eye(model.nq)[k] * eps)
                        - margin(q - np.eye(model.nq)[k] * eps)
                    )
                    / (2 * eps)
                    for k in range(model.nq)
                ]
            )
            errors.append(float(np.max(abs(analytic - finite))))
        assert max(errors) < 1e-6, (side, max(errors))
        # The old 45/20-degree compound pose must be caught geometrically.
        bad = q0.copy()
        bad[-2:] = np.deg2rad([45, 20])
        assert margin(bad) < 0
        c.update(q0)
        desired = q0.copy()
        desired[-2:] = np.deg2rad([45, 20])
        task = mink.PostureTask(model, cost=1.0)
        task.set_target(desired)
        for _ in range(100):
            v = mink.solve_ik(
                c,
                [task],
                0.02,
                "daqp",
                limits=[mink.ConfigurationLimit(model), cone],
                damping=1e-4,
            )
            c.integrate_inplace(v, 0.02)
        pose = native_pose(c, base, parents, names, world, side)
        angle = float(native_angles(fk(pose[None], parents, world), names, side)[0])
        assert angle <= PALM_BEND_DEGREES + 0.01, angle
        assert np.all(c.q >= model.jnt_range[:, 0] - 1e-6) and np.all(
            c.q <= model.jnt_range[:, 1] + 1e-6
        )
        # Helpers are children of a fully rolled forearm, not siblings.
        # Verify world-relative roll fractions and unchanged hand pose.
        for roll in np.deg2rad([-75, 75]):
            q = q0.copy()
            q[5] = roll
            c.update(q)
            before = native_pose(c, base, parents, names, world, side)
            gb = fk(before[None], parents, world)[0]
            after = distribute_forearm_roll(
                before.copy(), rig["rest"], parents, names, side, roll
            )
            ga = fk(after[None], parents, world)[0]
            e, w = [names.index(side + "_" + x) for x in ("Forearm", "Hand")]
            assert np.allclose(ga[w], gb[w], atol=1e-10)
            assert np.array_equal(after[:, :3, 3], before[:, :3, 3])
            axis = rig["rest"][w, :3, 3].copy()
            axis /= np.linalg.norm(axis)
            zero = gb[e, :3, :3] @ Rotation.from_rotvec(-axis * roll).as_matrix()
            rel = np.eye(4)
            for suffix in ("ForearmTwist01", "ForearmTwist02"):
                j = names.index(side + "_" + suffix)
                rel = rel @ rig["rest"][j]
                fraction = np.clip(
                    rel[:3, 3] @ axis / np.linalg.norm(rig["rest"][w, :3, 3]), 0, 1
                )
                expected = (
                    zero
                    @ Rotation.from_rotvec(axis * fraction * roll).as_matrix()
                    @ rel[:3, :3]
                )
                assert np.allclose(ga[j, :3, :3], expected, atol=1e-9)
        result[side] = dict(
            max_jacobian_error=max(errors),
            bounded_qp_bend_deg=angle,
            old_compound_pose_rejected=True,
            inherited_twist_distribution_verified=True,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
