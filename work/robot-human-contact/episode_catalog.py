"""Build source-only jobs and fresh rigid surface caches for arbitrary replays.

Task name is an output label, never a solver policy. Animated internal geometry
is rejected explicitly rather than silently treated as a rigid object.
"""

import argparse, json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
from surface_cache import triangles, shape


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--sources", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    for src in a.sources:
        src = src.resolve()
        z = np.load(src / "trajectory.npz")
        info = json.loads((src / "episode.json").read_text())
        key = a.task + "__" + src.name
        folder = out / key
        folder.mkdir()
        n = len(z["frame_index"])
        stage = Usd.Stage.Open(str(src / "replay.usdc"))
        fields = []
        errors = []
        for obj in sorted(
            k.rsplit("/", 1)[0] for k in z.files if k.endswith("/translation")
        ):
            roots = [p for p in stage.Traverse() if p.GetName() == obj]
            try:
                if len(roots) != 1:
                    raise ValueError("Ambiguous/missing object root: " + obj)
                root = roots[0]
                meshes = [
                    prim
                    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                    if prim.IsA(UsdGeom.Mesh)
                    and "collis" not in str(prim.GetPath()).lower()
                    and UsdGeom.Mesh(prim).ComputeVisibility(0) != "invisible"
                ]
                if not meshes:
                    raise ValueError("No visible mesh")
                # Replays may animate a descendant of the logical object root.
                # Anchor on a real mesh and verify rigid relative transforms.
                xf = UsdGeom.Xformable(meshes[0])
                matrices = np.stack(
                    [
                        np.asarray(xf.ComputeLocalToWorldTransform(float(f))).T
                        for f in range(n)
                    ]
                )
                inverse = np.linalg.inv(matrices)
                for prim in Usd.PrimRange(root):
                    if (
                        prim.IsA(UsdGeom.Mesh)
                        and UsdGeom.Mesh(prim).GetPointsAttr().GetNumTimeSamples() > 1
                    ):
                        raise ValueError(
                            "Deforming mesh needs per-frame surface adapter"
                        )
                for prim in meshes:
                    relative = inverse @ np.stack(
                        [
                            np.asarray(
                                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                                    float(f)
                                )
                            ).T
                            for f in range(n)
                        ]
                    )
                    if not np.allclose(relative, relative[0], atol=1e-5):
                        raise ValueError(
                            "Articulated child needs per-link surface adapter"
                        )
                scales = np.linalg.norm(matrices[:, :3, :3], axis=1)
                if not np.allclose(scales, scales[0], atol=1e-5):
                    raise ValueError("Changing scale needs dynamic surface adapter")
                target = folder / "objects" / obj
                shape(target, triangles(root), matrices)
                fields.append(str(target / "field.npz"))
            except Exception as exc:
                errors.append(dict(object=obj, error=repr(exc)))
        K = (
            np.diag(
                [640 / info["raw_head"]["width"], 360 / info["raw_head"]["height"], 1.0]
            )
            @ z["K_head"]
        )
        camera = folder / "extrinsics.npz"
        np.savez_compressed(
            camera,
            T_world_from_camera_usd=z["camera2env_head"],
            T_world_from_camera_cv=z["camera2env_head"] @ np.diag([1, -1, -1, 1]),
            K_fx_fy_cx_cy=np.tile([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], (n, 1)),
            timestamp_s=z["published_timestamp_s"],
        )
        jobs.append(
            dict(
                id=key,
                task=a.task,
                episode=src.name,
                frames=n,
                trajectory=str(src / "trajectory.npz"),
                robot_replay=str(src / "replay.usdc"),
                fields=fields,
                render_scene=str(src / "replay.usdc"),
                layout=None,
                original=str(src),
                robot_video=info["release_video"],
                robot_video_info=info["published_head"],
                official_camera=str(camera),
                missing=["surface_export_failed"] if errors or not fields else [],
                surface_errors=errors,
            )
        )
        print(key, "surface fields", len(fields), "errors", errors, flush=True)
    (out / "catalog.json").write_text(json.dumps(dict(schema=1, jobs=jobs), indent=2))


if __name__ == "__main__":
    main()
