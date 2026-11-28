"""Prepare fixed verification views of a refitted pour. The recorded view stays available."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from watering_views import camera_basis


def prepare(run, root, key):
    sys.path.insert(0, str(run / "a1-layout"))
    from prepare import h, fk

    base = run / "a1-recorded-camera"
    orig = base / "tasks" / key
    asset = root / key / "worker.npz"
    m = json.loads((root / key / "source.json").read_text())
    m.update(
        worker=str(asset), worker_sha256=hashlib.sha256(asset.read_bytes()).hexdigest()
    )
    dest = root / "tasks" / key
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "input.json").write_text(json.dumps(m, indent=1))
    shutil.copyfile(orig / "extrinsics.npz", dest / "extrinsics.npz")
    if key == "watering_plants_left_arm":
        for view in ("eyes", "overview"):
            src = base / view / key
            dest = root / view / key
            dest.mkdir(parents=True, exist_ok=True)
            md = json.loads((src / "input.json").read_text())
            md.update(worker=m["worker"], worker_sha256=m["worker_sha256"])
            (dest / "input.json").write_text(json.dumps(md, indent=1))
            shutil.copyfile(src / "extrinsics.npz", dest / "extrinsics.npz")
        return
    data = dict(np.load(asset))
    g = fk(data["local"], data["world_transform"])
    eyes = g[:, :, :3, 3][:, [h.idx(s + "_Eye") for s in "LR"]].mean(1)
    world = []
    for name in ("decanter", "redwine_glass"):
        obj = run / "a1-hoi-quality" / key / "objects" / name
        xyz = np.load(obj / "tri.npz")["tri"].reshape(-1, 3)
        hull = xyz[ConvexHull(xyz).vertices]
        T = np.load(obj / "field.npz")["T"]
        world.append(hull @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3])
    points = np.concatenate(world, axis=1)
    table=np.asarray(json.loads((Path(m['layout'])/'fit.json').read_text())['table_corners'])
    mid=table.mean(0)
    away=mid[:2]-eyes[0,:2];away/=np.linalg.norm(away)
    center=np.median(points[::20,::16,:2],axis=(0,1))
    observer=np.r_[center+.86*away,mid[2]+.57]
    for view in ("eyes", "overview"):
        data = dict(np.load(orig / "extrinsics.npz"))
        K = data["K_fx_fy_cx_cy"].copy()
        pos = (
            eyes
            if view == "eyes"
            else np.tile(
                observer,
                (len(eyes), 1),
            )
        )
        rays = (points - pos[:, None]).reshape(-1, 3)
        tangents = np.array([320.0, 180.0]) / K[0, :2]

        def frame_extent(angles, v):
            q = v @ camera_basis(*angles)
            return np.max(np.abs(q[:, :2] / np.maximum(q[:, 2:], 1e-5)) / tangents)

        avg = rays.mean(0)
        opt = minimize(
            frame_extent,
            [np.arctan2(avg[0], avg[1]), np.arctan2(avg[2], np.hypot(*avg[:2]))],
            args=(rays[:: max(1, len(rays) // 18000)],),
            method="Nelder-Mead",
        )
        cv = np.tile(np.eye(4), (len(pos), 1, 1))
        cv[:, :3, 3] = pos
        cv[:, :3, :3] = camera_basis(*opt.x)
        K[:, :2] *= 0.85 / frame_extent(opt.x, rays)
        K[:, 2:] = [320, 180]
        data.update(
            K_fx_fy_cx_cy=K,
            T_world_from_camera_cv=cv,
            T_camera_cv_from_world=np.linalg.inv(cv),
            T_world_from_camera_usd=cv @ np.diag([1.0, -1.0, -1.0, 1.0]),
        )
        dest = root / view / key
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest / "extrinsics.npz", **data)
        desc = (
            "Worker binocular midpoint with fixed gaze"
            if view == "eyes"
            else "Fixed frontal inspection camera across the table from the Worker"
        )
        (dest / "input.json").write_text(
            json.dumps(
                {
                    **m,
                    "camera_source": desc,
                    "view": view,
                    "full_body": view == "overview",
                    "first_camera_to_world_cv": cv[0].tolist(),
                    "K": K[0].tolist(),
                    "crosscheck": {},
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("keys", nargs="+")
    a = p.parse_args()
    for key in a.keys:
        prepare(a.run, a.root, key)
