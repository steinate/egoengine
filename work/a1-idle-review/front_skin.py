"""Carry the published ego-view garment/table corrections onto the same full-body mesh vertices."""
import numpy as np
from pxr import Usd, UsdGeom, Vt
from guard import correct
from worker_skin import bind_worker


def keep_surface_correction(run, stage, data, pose, source):
    template = Usd.Stage.CreateInMemory()
    mode = source.get("ego_mesh")
    bind_worker(run, template, data, forearms_only=mode == "forearms",
                both_sleeves=mode == "both_sleeves", sleeve_start=source.get("sleeve_start", .25))
    source_planes = np.asarray(source["worker_guard"]["outside_planes"])
    margin = source["worker_guard"]["clearance_m"]
    meshes = []
    for prim in Usd.PrimRange(template.GetPrimAtPath("/World/Worker")):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == "invisible":
            continue
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        offsets = np.cumsum(np.r_[0, counts[:-1]])
        triangles = []
        for j in range(1, counts.max()-1):
            head = offsets[counts > j+1]
            tri = np.stack((indices[head],indices[head+j],indices[head+j+1]),1)
            triangles.append(tri[(tri[:,0]!=tri[:,1]) & (tri[:,0]!=tri[:,2]) & (tri[:,1]!=tri[:,2])])
        triangles = np.concatenate(triangles)
        if not len(triangles):
            continue
        target = UsdGeom.Mesh(stage.GetPrimAtPath(prim.GetPath()))
        matrix = np.asarray(target.ComputeLocalToWorldTransform(0)).T
        meshes.append((target,matrix,np.linalg.inv(matrix),triangles))
    def guarded(frame):
        pose(frame)
        for mesh, matrix, inverse, triangles in meshes:
            xyz = np.asarray(mesh.GetPointsAttr().Get())
            world = xyz @ matrix[:3,:3].T + matrix[:3,3]
            moved = correct(world, triangles, source_planes, margin)
            if np.any(moved != world):
                local = moved @ inverse[:3,:3].T + inverse[:3,3]
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype("f4")))
    return guarded
