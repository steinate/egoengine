"""Choose a temporally continuous path between two bounded native IK solutions with dense contact tests."""

from pathlib import Path
import sys, shutil
import numpy as np
import open3d as o3
from quality import Human, ArmSkin, tensor
from scene_contacts import geometry
from solid_check import inside, TASKS
from objects import mesh_scene


def run(task, a0, a1, fixture, out):
    key, _, s = TASKS[task]
    d = dict(np.load(a0 / "worker.npz"))
    other = np.load(a1 / "worker.npz")
    z = dict(np.load(a1 / "probe.npz"))
    z.update(dict(np.load(fixture)))
    h = Human()
    hand = ArmSkin(h, s, d["local"], d["world_transform"], True)
    a = hand.params()
    b = ArmSkin(h, s, other["local"], d["world_transform"], True).params()
    M = z["T"]
    H = z["housing_pose"]
    hull = [v for k, v in z.items() if k.startswith("obj_")]
    fixed = [v for k, v in z.items() if k.startswith("housing_piece_")]
    ray = mesh_scene(geometry(key)[0]["link0"][0])
    n = len(M)
    choices = np.linspace(0, 1, 17)
    cost = []
    valid = []
    min_patches = []
    move = np.abs(np.diff(z["q"], prepend=z["q"][0])) > (
        0.00025 if task == "drawer" else np.deg2rad(0.25)
    )
    move[: int(z["b"])] = False
    move[int(z["e"]) :] = False
    for f in choices:
        q = a * (1 - f) + b * f
        v = np.concatenate(
            [
                hand.vertices(slice(i, i + 20), q[i : i + 20])[0].cpu().numpy()
                for i in range(0, n, 20)
            ]
        )
        link = (v - M[:, None, :3, 3]) @ M[:, :3, :3]
        deep = (
            np.maximum(
                inside(link, hull)[0].max(1),
                inside((v - H[:3, 3]) @ H[:3, :3], fixed)[0].max(1),
            )
            * 1000
        )
        gap = []
        for finger in ("Thumb", "Index", "Mid"):
            pts = link[:, hand.dom == h.idx(s + "_" + finger + "3")]
            dist = (
                ray.compute_distance(
                    o3.core.Tensor(np.ascontiguousarray(pts, "f4")), nthreads=2
                ).numpy()
                * 1000
            )
            gap.append(np.partition(dist, 3, axis=1)[:, 3])
        gap = np.sort(gap, axis=0)[1]
        valid.append((deep <= 1.88) & (~move | (gap <= 3.95)))
        cost.append(
            0.15 * (1 - f) ** 2
            + 0.02 * gap.clip(0, 8) ** 2
            + np.maximum(deep - 1, 0) ** 2
        )
    valid = np.stack(valid, axis=1)
    cost = np.stack(cost, axis=1)
    if not valid.any(1).all():
        raise ValueError(
            "No feasible grasp at frames " + str(np.flatnonzero(~valid.any(1)))
        )
    score = cost[0].copy()
    score[~valid[0]] = np.inf
    back = []
    step = choices[:, None] - choices[None, :]
    transition = 40 * step**2
    for i in range(1, n):
        candidates = score[:, None] + transition
        parent = candidates.argmin(0)
        back.append(parent)
        score = candidates[parent, np.arange(len(choices))] + cost[i]
        score[~valid[i]] = np.inf
    path = [score.argmin()]
    for parent in reversed(back):
        path.append(parent[path[-1]])
    weight = choices[np.array(path[::-1])]
    q = a * (1 - tensor(weight[:, None])) + b * tensor(weight[:, None])
    d["local"][:, hand.js, :3, :3] = hand.rotations(q).detach().cpu().numpy()
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "worker.npz", **d)
    np.save(out / "blend.npy", weight)
    shutil.copyfile(a1 / "retarget.json", out / "retarget.json")
    print("change", np.abs(np.diff(weight)).max(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], *[Path(k) for k in sys.argv[2:]])
