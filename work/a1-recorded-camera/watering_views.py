"""Prepare an aligned replay and fixed Worker eye shot spanning the watering-can sweep."""

from pathlib import Path
import argparse, hashlib, json, shutil, sys
import numpy as np
from scipy.optimize import minimize
from pxr import Usd, UsdGeom, Gf


def camera_basis(yaw, pitch):
    forward = np.array(
        [np.cos(pitch) * np.sin(yaw), np.cos(pitch) * np.cos(yaw), np.sin(pitch)]
    )
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    return np.stack([right, np.cross(forward, right), forward], axis=1)


def prepare(run, out, active_worker=None):
    sys.path.insert(0, str(run / "a1-layout"))
    from prepare import h, fk

    for side in ("left", "right"):
        key = f"watering_plants_{side}_arm"
        source = run / "a1-recorded-camera/tasks" / key
        saved = run / "a1-recorded-camera/watering/source" / key
        if (saved / "input.json").is_file():
            source = saved
        m = json.loads((source / "input.json").read_text())
        if side == "left":
            worker = out / "left/parked.npz" if not active_worker else active_worker
            m.update(
                worker=str(worker),
                worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
            )
            aligned = out / "aligned" / key
            aligned.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / "extrinsics.npz", aligned / "extrinsics.npz")
            (aligned / "input.json").write_text(json.dumps(m, indent=1))
        w = np.load(m["worker"])
        n = m["frames"]
        eyes = fk(w["local"], w["world_transform"])[:, :, :3, 3][
            :, [h.idx("L_Eye"), h.idx("R_Eye")]
        ].mean(1)
        data = dict(np.load(source / "extrinsics.npz"))
        stage = Usd.Stage.Open(m["stage"])
        stage.SetEditTarget(stage.GetSessionLayer())
        if m["layout"]:
            layout = Path(m["layout"])
            raw = np.load(layout / "motion.npz")
            spec = json.loads((layout / "fit.json").read_text())["paths"]
            paths = [
                (path, raw[k])
                for k, path in spec.items()
                if k.split("/")[2] in ("watering_can", "plant")
            ]
        else:
            folder = Path(m["original"])
            raw = np.load(folder / "objects.npz")
            paths = [
                (path + ".xformOp:transform:episode", raw[k])
                for k, path in json.loads((folder / "retarget.json").read_text())[
                    "paths"
                ].items()
                if k in ("watering_can", "plant")
            ]
        assert len(paths) == 2
        dirs = []
        observation_rays = []
        observer = eyes[0] + np.array([0.49 if side == "left" else -0.49, -0.14, 0.19])
        native_K = data["K_fx_fy_cx_cy"]
        for path, track in paths:
            attr = stage.GetAttributeAtPath(path)
            prim = attr.GetPrim()
            xf = UsdGeom.Xformable(prim)
            meshes = []
            attr.Set(Gf.Matrix4d(track[0].T.tolist()))
            origin = np.asarray(
                xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            ).T
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                if (
                    not child.IsA(UsdGeom.Mesh)
                    or "collis" in str(child.GetPath()).lower()
                ):
                    continue
                mesh = UsdGeom.Mesh(child)
                if mesh.ComputeVisibility() == "invisible" or mesh.ComputePurpose() in (
                    "guide",
                    "proxy",
                ):
                    continue
                points = np.asarray(mesh.GetPointsAttr().Get())
                transform = np.linalg.solve(
                    origin,
                    np.asarray(
                        mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    ).T,
                )
                meshes.append(points @ transform[:3, :3].T + transform[:3, 3])
            v = np.concatenate(meshes)
            from scipy.spatial import ConvexHull

            hull = v[ConvexHull(v).vertices]
            for i in range(n):
                attr.Set(Gf.Matrix4d(track[i].T.tolist()))
                X = np.asarray(
                    xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                ).T
                world = hull @ X[:3, :3].T + X[:3, 3]
                dirs.append(world - eyes[i])
                observation_rays.append(world - observer)
        rays = np.concatenate(dirs)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        # For perspective fit, extrema of the convex hull of the unit rays suffice.
        K = data["K_fx_fy_cx_cy"]
        fx, fy, cx, cy = K[0]
        half = np.array([min(cx, 640 - cx) / fx, min(cy, 360 - cy) / fy])

        def utilization(angles, points):
            view = points @ camera_basis(*angles)
            if view[:, 2].min() <= 0:
                return 1e3 - view[:, 2].min()
            return (np.abs(view[:, :2] / view[:, 2:]) / half).max()

        u = rays.mean(0)
        start = [np.arctan2(u[0], u[1]), np.arctan2(u[2], np.hypot(*u[:2]))]
        subset = rays[:: max(1, len(rays) // 22000)]
        opt = minimize(
            utilization,
            start,
            args=(subset,),
            method="Nelder-Mead",
            options={"maxiter": 120},
        )
        used = utilization(opt.x, rays)
        if used >= 1e3:
            raise ValueError("Subject passes behind the eye")
        # Only widen the secondary eye lens if the full trajectory needs it.
        scale = min(1.0, 0.91 / used)
        K = K.copy()
        K[:, :2] *= scale
        cv = np.tile(np.eye(4), (n, 1, 1))
        cv[:, :3, :3] = camera_basis(*opt.x)
        cv[:, :3, 3] = eyes
        data.update(
            T_world_from_camera_cv=cv,
            T_camera_cv_from_world=np.linalg.inv(cv),
            T_world_from_camera_usd=cv @ np.diag([1.0, -1.0, -1.0, 1.0]),
            K_fx_fy_cx_cy=K,
        )
        dest = out / "eyes" / key
        dest.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(dest / "extrinsics.npz", **data)
        eye = {
            **m,
            "view": "eyes",
            "camera_source": "Worker binocular midpoint, fixed level-roll gaze fitted to recorded can and plant sweep",
            "first_camera_to_world_cv": cv[0].tolist(),
            "K": K[0].tolist(),
            "convention": "OpenCV camera, eye-view focal length fitted to whole episode",
            "crosscheck": {},
            "max_normalized_extent": used * scale,
            "focal_scale": scale,
        }
        (dest / "input.json").write_text(json.dumps(eye, indent=1))
        rays = np.concatenate(observation_rays)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        u = rays.mean(0)
        start = [np.arctan2(u[0], u[1]), np.arctan2(u[2], np.hypot(*u[:2]))]
        opt = minimize(
            utilization,
            start,
            args=(rays[:: max(1, len(rays) // 22000)],),
            method="Nelder-Mead",
        )
        used = utilization(opt.x, rays)
        if used >= 1e3:
            raise ValueError("Object passes behind observation camera")
        new_scale = 0.84 / used
        K = native_K.copy()
        K[:, :2] *= new_scale
        cv[:, :3, :3] = camera_basis(*opt.x)
        cv[:, :3, 3] = observer
        data.update(
            T_world_from_camera_cv=cv,
            T_camera_cv_from_world=np.linalg.inv(cv),
            T_world_from_camera_usd=cv @ np.diag([1.0, -1.0, -1.0, 1.0]),
            K_fx_fy_cx_cy=K,
        )
        dest = out / "overview" / key
        dest.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(dest / "extrinsics.npz", **data)
        view = {
            **eye,
            "view": "overview",
            "full_body": True,
            "camera_source": "Fixed inspection camera beside the Worker, on the side opposite the grasp",
            "first_camera_to_world_cv": cv[0].tolist(),
            "K": K[0].tolist(),
            "convention": "OpenCV, independent inspection camera",
            "max_normalized_extent": 0.84,
            "focal_scale": new_scale,
        }
        (dest / "input.json").write_text(json.dumps(view, indent=1))
        print(side, "eyes", scale, "overview", new_scale, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--active-worker", type=Path)
    a = p.parse_args()
    prepare(a.run, a.out, a.active_worker)
