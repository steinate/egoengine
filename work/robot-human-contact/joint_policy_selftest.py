"""Real-asset tests for recovered limits and native/exported agreement."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import Skin, fk
from thumb_model import axes, project, project_torch
from native_joint_review import review
from joint_policy import POLICY, POLICY_SHA256
from solve_motion import RULE
from worker_model import build_model, native_pose
import mink, torch

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
a = p.parse_args()
rig = np.load(a.run / "human41/output/worker-mocap-prior.npz")
names = [s.split("/")[-1] for s in rig["names"]]
rest = rig["rest"]
parents = rig["parents"]
base = rest.copy()
world = np.eye(4)
g = fk(base[None], parents, world)[0]
for s in "LR":
    u, e = [names.index(s + "_" + d) for d in ("Upperarm", "Forearm")]
    v = g[e, :3, 3] - g[u, :3, 3]
    v /= np.linalg.norm(v)
    turn = Rotation.align_vectors([[0, 0, -1]], v[None])[0].as_matrix()
    base[u, :3, :3] = g[parents[u], :3, :3].T @ turn @ g[u, :3, :3]
skins = {
    s: Skin(a.run / "a1-slender-grip" / ("skin-" + s + ".npz"), rig, s) for s in "LR"
}
assert RULE["elbow_degrees"] == [30, 130] and RULE["forearm_degrees"] == [-50, 50]
assert POLICY["four_finger_shared_max"] == [68, 85, 65]
rng = np.random.default_rng(12)
results = {}
for s in "LR":
    ax = axes(rig, skins[s], s)
    values = rng.normal(0, 0.5, (100, 9))
    bounded = project(values, ax)
    t = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    output = project_torch(t, ax)
    output.square().sum().backward()
    assert np.isfinite(t.grad.numpy()).all()
    assert np.allclose(output.detach().numpy(), bounded, atol=1e-10)
    assert np.allclose(project(bounded, ax), bounded, atol=1e-10)
    model, q0, _, _ = build_model(
        rest,
        base,
        parents,
        names,
        world,
        np.zeros((2, 3)),
        dict(support_bounds=[[-1, -1, -3], [1, 1, -2]], head_camera_position=[5, 5, 5]),
        RULE,
        s,
    )
    c = mink.Configuration(model, q=q0)
    clips = []
    for k, q in enumerate(
        rng.uniform(model.jnt_range[:, 0], model.jnt_range[:, 1], (100, model.nq))
    ):
        q[-2:] = 0  # cone separately tested by wrist_selftest
        if k < 2:
            q[4] = model.jnt_range[4, k]
        c.update(q)
        local = native_pose(c, base, parents, names, world, s)
        for d, digit in enumerate(("Thumb", "Index", "Mid", "Ring", "Pinky")):
            for j in range(3):
                ix = names.index(s + "_" + digit + str(j + 1))
                rv = (
                    bounded[k, 3 * j : 3 * j + 3]
                    if d == 0
                    else np.array(
                        [
                            0,
                            0,
                            (-1 if s == "L" else 1)
                            * np.deg2rad(POLICY["four_finger_shared_max"][j]),
                        ]
                    )
                )
                local[ix, :3, :3] = (
                    rest[ix, :3, :3] @ Rotation.from_rotvec(rv).as_matrix()
                )
        clips.append(local)
    clip = np.array(clips)
    G = fk(clip, parents, world)
    check = review(clip, G, rig, skins, {s})
    assert check["passed"], {
        side: {k: v for k, v in rows.items() if v["failed_frames"]}
        for side, rows in check["sides"].items()
    }
    elbow = check["sides"][s]["elbow_geometric"]
    assert (
        abs(elbow["min_deg"] - 30) < 1e-6 and abs(elbow["max_deg"] - 130) < 1e-6
    ), elbow
    # Deliberate exported-bone corruption must be caught independently of q.
    j = names.index(s + "_Index2")
    clip[20, j, :3, :3] = (
        rest[j, :3, :3] @ Rotation.from_rotvec([0.3, 0, 0]).as_matrix()
    )
    corrupt = review(clip, fk(clip, parents, world), rig, skins, {s})
    assert (
        not corrupt["passed"]
        and 20 in corrupt["sides"][s]["Index2_offaxis"]["failed_frames"]
    )
    results[s] = dict(
        real_asset_poses=100,
        geometric_elbow=elbow,
        thumb_axes=ax.tolist(),
        numpy_torch_gradients=True,
        native_corruption_detected=True,
    )
print(
    json.dumps(
        dict(status="pass", policy_sha256=POLICY_SHA256, sides=results), indent=2
    )
)
