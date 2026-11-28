"""Independently reproject the published native hands and forearms using the unmodified episode cameras."""

import argparse, json, sys
from pathlib import Path
import numpy as np


class Rig:
    def __init__(self, root):
        with np.load(root / "human41/output/worker-mocap-prior.npz") as z:
            self.names = [s.split("/")[-1] for s in z["names"]]
            self.parents = z["parents"]
        self.idx = self.names.index

    def fk(self, local, world):
        transforms = np.empty_like(local)
        for j, parent in enumerate(self.parents):
            transforms[:, j] = (transforms[:, parent] if parent >= 0 else world) @ local[:, j]
        return transforms


class Skin:
    def __init__(self, file):
        with np.load(file) as z:
            assert z["format"].item() == b"csr"
            self.weight = z["data"][:, None]
            self.index = z["indices"]
            self.rows = z["indptr"][:-1]
            assert np.all(np.diff(z["indptr"]) > 0)

    def __matmul__(self, bones):
        return np.add.reduceat(self.weight * bones[self.index], self.rows, axis=0)


def inspect(key, base, new, rigdir):
    h = Rig(rigdir)
    old = base / "final" / key
    upd = new / "final" / key
    cfg = json.loads((old / "config.json").read_text())
    qa = json.loads((upd / "idle.json").read_text())

    def world(path):
        with np.load(path / "worker.npz") as z:
            return h.fk(z["local"], z["world_transform"])

    oldG = world(old)
    newG = world(upd)
    assert np.array_equal(oldG[:, h.idx("Head")], newG[:, h.idx("Head")])
    sides = {}
    for side, arm in qa["sides"].items():
        mask = np.zeros(len(newG), bool)
        hold = mask.copy()
        for b, z in arm["parked"]:
            mask[b:z] = True
        for b, z in arm["contacts"]:
            hold[b:z] = True
        bone = [
            j
            for j, name in enumerate(h.names)
            if name.startswith(side + "_")
            and any(
                label in name
                for label in (
                    "Upperarm",
                    "Forearm",
                    "Hand",
                    "Thumb",
                    "Index",
                    "Mid",
                    "Ring",
                    "Pinky",
                )
            )
        ]
        if not arm["contacts"]:
            assert mask.all()
        assert np.array_equal(oldG[hold][:, bone], newG[hold][:, bone])
        if not cfg.get("interaction_windows"):
            raise ValueError(key)
        L = Skin(rigdir / (side + ".npz"))
        row = {}
        for v, view in cfg["views"].items():
            if not (v == "eyes" or (v == "tasks" and not view["input"].get("full_body"))):
                continue
            z = np.load(base / "review" / v / key / "extrinsics.npz")
            cnt = [0, 0]
            T = z["T_camera_cv_from_world"]
            K = z["K_fx_fy_cx_cy"]
            z.close()
            for i in np.flatnonzero(mask):
                for j, gg in enumerate((oldG, newG)):
                    p = L @ gg[i, :, :3, :].transpose(0, 2, 1).reshape(-1, 3)
                    x, y, depth = (p @ T[i, :3, :3].T + T[i, :3, 3]).T
                    fx, fy, cx, cy = K[i]
                    planes = np.stack(
                        (
                            fx * x + cx * depth,
                            (640 - cx) * depth - fx * x,
                            fy * y + cy * depth,
                            (360 - cy) * depth - fy * y,
                            depth - 0.015,
                        )
                    )
                    if j == 0:
                        cnt[0] += int((planes.min(0) > 0).any())
                    else:
                        cnt[1] += int(planes.max(1).min() >= 0)
            assert cnt[1] == 0, (key, side, v, cnt)
            row[v] = dict(
                parked=int(mask.sum()),
                old_frames_with_vertex_in_frustum=cnt[0],
                new_frames_without_separating_plane=cnt[1],
            )
        sides[side] = row
    return sides


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("incoming", type=Path)
    ap.add_argument("rig", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    result = {
        p.parent.name: inspect(p.parent.name, a.baseline, a.incoming, a.rig)
        for p in sorted((a.baseline / "final").glob("*/config.json"))
    }
    a.output.write_text(json.dumps(result))
    print("Verified", len(result), "tasks")
