"""Small adapter tests: nearest-neighbor gradients and native rig FK agreement."""

import argparse
from pathlib import Path
import numpy as np


def contact():
    import torch
    from contactopt_kernel import knn_points, calculate_contact_capsule

    x = torch.tensor([[[0.0002, 0.0, 0.002], [0.003, 0.0, 0.002]]], requires_grad=True)
    y = torch.tensor([[[0.0, 0.0, 0.0], [0.004, 0.0, 0.0]]])
    d, ids, points = knn_points(x, y)
    assert ids.tolist() == [[[0], [1]]]
    assert torch.allclose(d, ((x - points[:, :, 0]) ** 2).sum(-1, keepdim=True))
    normal = torch.zeros_like(y)
    normal[..., 2] = 1
    _, c = calculate_contact_capsule(x, torch.zeros_like(x), y, normal)
    assert c.shape == (1, 2, 1) and torch.isfinite(c).all()
    (d.sum() + c.sum()).backward()
    assert torch.isfinite(x.grad).all()
    print("ContactOpt Torch KNN / contact / gradient adapter: PASS")


def native(run):
    import mink
    from scipy.spatial.transform import Rotation
    from geometry import fk
    from worker_model import build_model, native_pose
    from solve_motion import RULE

    rig = np.load(run / "human41/output/worker-mocap-prior.npz")
    base = rig["rest"].copy()
    names = [n.split("/")[-1] for n in rig["names"]]
    parents = rig["parents"]
    W = np.eye(4)
    G = fk(base[None], parents, W)[0]
    for s in "LR":
        u = names.index(s + "_Upperarm")
        e = names.index(s + "_Forearm")
        d = G[e, :3, 3] - G[u, :3, 3]
        d /= np.linalg.norm(d)
        R = Rotation.align_vectors([[0.0, 0.0, -1.0]], d[None])[0].as_matrix()
        base[u, :3, :3] = G[parents[u], :3, :3].T @ R @ G[u, :3, :3]
    scene = dict(
        support_bounds=[[-1, -1, -3], [1, 1, -2]], head_camera_position=[5, 5, 5]
    )
    rng = np.random.default_rng(17)
    for s in "LR":
        model, q0, _, _ = build_model(
            rig["rest"],
            base,
            parents,
            names,
            W,
            np.array([[0, 0.1, 0], [0.02, 0.1, 0]]),
            scene,
            RULE,
            s,
        )
        c = mink.Configuration(model, q=q0)
        for q in rng.uniform(
            model.jnt_range[:, 0], model.jnt_range[:, 1], (100, model.nq)
        ):
            c.update(q)
            pose = native_pose(c, base, parents, names, W, s)
            assert np.array_equal(pose[:, :3, 3], base[:, :3, 3])
        print(s + " native rig / MuJoCo FK / bone lengths: 100 random poses PASS")


def trajectory():
    import mink, mujoco
    from trajectory_qp import solve, project_velocity_seed

    seed = np.zeros((40, 1))
    seed[20:] = 0.15
    projected = project_velocity_seed(
        seed, np.arange(40) * 0.05, np.array([0.1]), np.array([[-1.0, 1.0]])
    )
    assert projected[19, 0] > 0.03 and projected[20, 0] < 0.12
    assert np.max(abs(np.diff(projected[:, 0]))) <= 0.00501

    model = mujoco.MjModel.from_xml_string(
        """<mujoco><compiler angle="radian"/><worldbody><body pos="0 0 .2">
      <joint name="x" type="slide" axis="1 0 0" range="-1 1"/><joint name="y" type="slide" axis="0 1 0" range="-1 1"/>
      <joint name="z" type="slide" axis="0 0 1" range="-1 1"/><joint name="r" axis="0 0 1" range="-1 1"/>
      <geom type="sphere" size=".01"/><site name="tip" pos="0 .1 0"/></body></worldbody></mujoco>"""
    )
    cfg = mink.Configuration(model)
    task = mink.FrameTask("tip", "site", position_cost=100, orientation_cost=0)
    times = np.arange(50) * 0.05
    targets = np.c_[times * 0.01, np.full(50, 0.1), np.full(50, 0.2)]

    def set_frame(f):
        task.set_target(mink.SE3.from_translation(targets[f]))

    q, reports = solve(
        cfg,
        [task],
        [mink.ConfigurationLimit(model)],
        set_frame,
        np.zeros((50, 4)),
        times,
        np.array([0.12, 0.12, 0.12, 2.0]),
        window=16,
        overlap=4,
    )
    errors = []
    for f in range(50):
        cfg.update(q[f])
        errors.append(
            np.linalg.norm(
                cfg.get_transform_frame_to_world("tip", "site").translation()
                - targets[f]
            )
        )
    assert max(errors) < 0.001, max(errors)
    assert (
        np.abs(np.diff(q, axis=0)) <= np.array([0.12, 0.12, 0.12, 2.0]) * 0.05 + 1e-5
    ).all()
    print(
        "Window overlap / tracking / source-time velocity constraints: PASS",
        max(errors),
    )


def collision():
    import mink, mujoco
    from collision_limit import RecoveringCollisionLimit

    model = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody>
      <body mocap="true"><geom name="box" type="box" size=".1 .1 .1"/></body>
      <body pos=".05 0 0"><joint type="slide" axis="1 0 0" range="-1 1"/>
      <geom name="sphere" type="sphere" size=".01"/></body></worldbody></mujoco>"""
    )
    cfg = mink.Configuration(model)
    limit = RecoveringCollisionLimit(
        model,
        geom_pairs=[(["box"], ["sphere"])],
        minimum_distance_from_collisions=0.003,
        collision_detection_distance=0.15,
    )
    assert len(limit.geom_id_pairs) == 1
    a, b = limit.geom_id_pairs[0]
    before = mujoco.mj_geomDistance(model, cfg.data, a, b, 1.0, None)
    task = mink.PostureTask(model, cost=0.1)
    task.set_target(cfg.q.copy())
    assert limit.compute_qp_inequalities(cfg, 0.02).h[0] < 0
    for _ in range(60):
        v = mink.solve_ik(
            cfg, [task], 0.02, "daqp", limits=[mink.ConfigurationLimit(model), limit]
        )
        cfg.integrate_inplace(v, 0.02)
    after = mujoco.mj_geomDistance(model, cfg.data, a, b, 1.0, None)
    assert before < -0.01 and after > 0.0029, (before, after)
    print("Penetrating seed recovery with official Mink Jacobian: PASS", before, after)


def hand_surface():
    import mink, mujoco
    from hand_sdf_limit import HandSurfaceLimit

    model = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody><body name="hand" pos="0 0 -.01">
      <joint type="slide" axis="0 0 1" range="-1 1"/><geom type="sphere" size=".001"/>
      </body></worldbody></mujoco>"""
    )
    cfg = mink.Configuration(model)
    limit = HandSurfaceLimit(
        model,
        {"hand": np.zeros((1, 1, 3))},
        [],
        [{"bounds": [[-1, -1, -0.1], [1, 1, 0]]}],
    )
    constraint = limit.compute_qp_inequalities(cfg, 0.02)
    assert np.allclose(constraint.G, [[-1.0]]) and constraint.h[0] < 0
    task = mink.PostureTask(model, cost=0.1)
    task.set_target(cfg.q.copy())
    for _ in range(60):
        cfg.integrate_inplace(
            mink.solve_ik(
                cfg,
                [task],
                0.02,
                "daqp",
                limits=[mink.ConfigurationLimit(model), limit],
            ),
            0.02,
        )
    assert cfg.data.xpos[model.body("hand").id, 2] >= -0.00101
    print("Native hand sample / SDF normal / Mink point Jacobian recovery: PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "kind", choices=["contact", "native", "trajectory", "collision", "hand_surface"]
    )
    p.add_argument("--run", type=Path)
    a = p.parse_args()
    if a.kind == "contact":
        contact()
    elif a.kind == "native":
        native(a.run)
    elif a.kind == "trajectory":
        trajectory()
    elif a.kind == "hand_surface":
        hand_surface()
    else:
        collision()
