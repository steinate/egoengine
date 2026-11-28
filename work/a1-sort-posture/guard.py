"""Native Worker soft-surface contact with the tabletop and external-surface ego rendering."""

from pathlib import Path
import json
import numpy as np
from pxr import Usd, UsdGeom, Sdf, Vt


def correct(points, tri, planes, clearance):
    # Each retained triangle must be on the exterior of at least one support plane.
    # Project all three vertices together. This includes table-edge crossings between vertices.
    out = points.copy()
    for _ in range(12):
        sd = out @ planes[:, :3].T + planes[:, 3]
        # Tris with all corners above the tabletop cannot penetrate it.
        near = tri[(sd[tri, 0].min(1) < clearance - 1e-7)]
        if not len(near):
            break
        interval = sd[near].min(1)
        choice = interval.argmax(1)
        bad = interval[np.arange(len(choice)), choice] < clearance - 1e-7
        if not bad.any():
            break
        for face, p in zip(near[bad], choice[bad]):
            axis = planes[p, :3]
            dep = clearance - (out[face] @ axis + planes[p, 3])
            out[face] += np.maximum(dep, 0)[:, None] * axis
    else:
        raise ValueError("table collision projection failed to converge")
    return out


def guarded_pose(stage, native, settings, T, directory):
    planes = np.asarray(settings["outside_planes"])
    margin = settings["clearance_m"]
    meshes = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Worker")):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        me = UsdGeom.Mesh(prim)
        if me.ComputeVisibility() == "invisible":
            continue
        idx = np.asarray(me.GetFaceVertexIndicesAttr().Get()).copy()
        count = np.asarray(me.GetFaceVertexCountsAttr().Get())
        head = np.cumsum(np.r_[0, count[:-1]])
        face_ids = []
        tris = []
        for j in range(1, count.max() - 1):
            ids = np.flatnonzero(count > j + 1)
            off = head[ids]
            f = np.stack([idx[off], idx[off + j], idx[off + j + 1]], 1)
            valid = (f[:, 0] != f[:, 1]) & (f[:, 0] != f[:, 2]) & (f[:, 1] != f[:, 2])
            face_ids.append(ids[valid])
            tris.append(f[valid])
        tri = np.concatenate(tris)
        ids = np.concatenate(face_ids)
        A = np.asarray(me.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        B = np.linalg.inv(A)
        winding = -1 if me.GetOrientationAttr().Get() == "leftHanded" else 1
        meshes.append((me, tri, ids, idx, count, head, A, B, winding))
    rows = np.zeros((len(T), 3))

    def pose(i):
        native(i)
        eye = T[i, :3, 3]
        with Sdf.ChangeBlock():
            for me, tri, ids, idx, count, head, A, B, winding in meshes:
                local = np.asarray(me.GetPointsAttr().Get())
                src = local @ A[:3, :3].T + A[:3, 3]
                dst = correct(src, tri, planes, margin)
                diff = np.linalg.norm(dst - src, axis=1)
                worst = diff.max()
                rows[i, 0] = max(rows[i, 0], worst)
                rows[i, 1] += (diff > 1e-6).sum()
                if worst:
                    local = dst @ B[:3, :3].T + B[:3, 3]
                    me.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype("f")))
                    vv = local[tri]
                    fn = np.cross(vv[:, 1] - vv[:, 0], vv[:, 2] - vv[:, 0])
                    norm = np.stack(
                        [
                            np.bincount(
                                tri.T.ravel(),
                                np.tile(fn[:, j], 3),
                                minlength=len(local),
                            )
                            for j in range(3)
                        ],
                        1,
                    )
                    norm /= np.maximum(
                        np.linalg.norm(norm, axis=1, keepdims=True), 1e-12
                    )
                    me.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(norm.astype("f")))
                    me.GetExtentAttr().Set(
                        Vt.Vec3fArray.FromNumpy(
                            np.array([local.min(0), local.max(0)], dtype="f")
                        )
                    )
                # Single-sided ray visibility on the deformed native faces, independent of RTX
                # material overrides. Keep each native material subset and polygon slot unchanged.
                vv = dst[tri]
                fn = winding * np.cross(vv[:, 1] - vv[:, 0], vv[:, 2] - vv[:, 0])
                front = np.einsum("ij,ij->i", fn, eye - vv[:, 0]) > 0
                keep = np.ones(len(count), bool)
                np.logical_and.at(keep, ids, front)
                indices = np.where(
                    np.repeat(keep, count), idx, np.repeat(idx[head], count)
                ).astype("i4")
                me.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))
                rows[i, 2] += np.count_nonzero(~keep)

    def receipt():
        np.savez_compressed(
            directory / "surface-by-frame.npz",
            rows=rows,
            columns=["peak_displacement_m", "corrected_vertices", "backfaces"],
        )
        return dict(
            frames=len(rows),
            max_surface_offset_mm=float(rows[:, 0].max() * 1000),
            margin_mm=margin * 1000,
        )

    return pose, receipt
