"""Check the released robot time base, Worker joint manifold, collision and moving-surface patches."""

from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import open3d as o3
from scipy.spatial.transform import Rotation
from articulated_contact import TASKS
from quality import Human, ArmSkin, RUN, write
from scene_contacts import geometry
from release import body
from objects import mesh_scene
from self_contact import run as self_contact


def inspect(task, folder):
    key, version, active = TASKS[task]
    old = np.load(RUN / "a1-hoi-refinement/three-task" / version / "worker.npz")
    data = np.load(folder / "worker.npz")
    z = np.load(folder / "probe.npz")
    parts, table, _ = geometry(key)
    human = Human()
    solid = json.loads((folder / "solid-check.json").read_text())
    stationary = body(human, data["local"], data["world_transform"])
    movement = np.abs(np.diff(z["q"], prepend=z["q"][0])) > (
        0.00025 if task == "drawer" else np.deg2rad(0.25)
    )
    b, e = int(z["b"]), int(z["e"])
    movement[:b] = False
    movement[e:] = False
    out = {
        "stance_deg": stationary["max_torso_tilt_deg"],
        "source_arrays_identical": all(
            np.array_equal(old[k], data[k])
            for k in ["time", "source_frame", "ego", "front", "world_transform"]
        ),
    }
    min_open = 1.0e6
    max_vel = max_acc = max_limit = 0.0
    for side in ["L", "R"]:
        model = ArmSkin(human, side, data["local"], data["world_transform"], True)
        max_limit = max(max_limit, float(model.deviation().max()))
        R = data["local"][:, model.js, :3, :3]
        rv = (
            Rotation.from_matrix(
                (R[:-1].transpose(0, 1, 3, 2) @ R[1:]).reshape(-1, 3, 3)
            )
            .as_rotvec()
            .reshape(len(R) - 1, -1, 3)
        )
        max_vel = max(max_vel, float(np.rad2deg(np.linalg.norm(rv, axis=2).max())))
        max_acc = max(
            max_acc,
            float(np.rad2deg(np.linalg.norm(np.diff(rv, axis=0), axis=2).max())),
        )
        pts = np.concatenate(
            [
                model.vertices(slice(i, i + 18))[0].cpu().numpy()
                for i in range(0, len(R), 18)
            ]
        )
        min_open = min(min_open, float(pts[:9, :, 2].min() - table))
        for name, (tri, M) in parts.items():
            ray = mesh_scene(tri)
            p = ((pts[:9] - M[:9, None, :3, 3]) @ M[:9, :3, :3]).astype("f4")
            d = ray.compute_distance(
                o3.core.Tensor(np.ascontiguousarray(p)), nthreads=3
            ).numpy()
            min_open = min(min_open, float(d.min()))
            if side == active and name == "link0":
                near = []
                for digit in ("Thumb", "Index", "Mid"):
                    ids = np.flatnonzero(
                        model.dom == human.idx(side + "_" + digit + "3")
                    )
                    p = ((pts[:, ids] - M[:, None, :3, 3]) @ M[:, :3, :3]).astype("f4")
                    d = ray.compute_distance(
                        o3.core.Tensor(np.ascontiguousarray(p)), nthreads=3
                    ).numpy()
                    near.append((d < 0.004).sum(1) >= 4)
                out["two_patch_moving_fraction"] = float(
                    np.mean((np.sum(near, axis=0) >= 2)[movement])
                )
    self_contact(human, folder.resolve())
    self_result = json.loads((folder / "self_collision-verdict.json").read_text())
    out.update(
        opening_mm=1000 * min_open,
        max_step_deg=max_vel,
        max_step_delta_deg=max_acc,
        max_off_manifold_deg=max_limit,
        solid_penetration_mm=max(
            v for d in solid.values() for k, v in d.items() if k.endswith("deepest_mm")
        ),
        self_collision_passed=self_result["passed"],
    )
    out["passed"] = bool(
        out["source_arrays_identical"]
        and out["stance_deg"] <= 5
        and stationary["max_stationary_joint_change"] < 1e-5
        and out["opening_mm"] >= 8
        and out["solid_penetration_mm"] <= 2
        and max_limit <= 1
        and max_vel <= 12
        and max_acc <= 4
        and self_result["passed"]
        and out["two_patch_moving_fraction"] >= 0.95
    )
    out["worker_sha256"] = hashlib.sha256(
        (folder / "worker.npz").read_bytes()
    ).hexdigest()
    write(folder / "kinematic-gate.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    inspect(sys.argv[1], Path(sys.argv[2]))
