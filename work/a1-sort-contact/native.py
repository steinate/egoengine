"""Cross-check contact on the exact USD-renderer skinned body against the two distinct CADs."""
from pathlib import Path
import sys
import numpy as np
import open3d as o3
from pxr import Usd,UsdSkel,UsdGeom,Gf
run=Path.cwd()
sys.path.insert(0,str(run/"a1-microwave"))
from worker_skin import bind_worker
sys.path.insert(0,str(run/"a1-joint-replan/code"))
from verify import triangles
from joints import write,read

def inspect(source,output):
    source=Path(source)
    k="sort_the_rubbish_2l2r"
    dr=run/"a1-sort-grasps/accepted"/k
    info=read(dr/"view/input.json")
    original=Usd.Stage.Open(info["stage"])
    scene=Usd.Stage.CreateInMemory()
    pose=bind_worker(run,scene,dict(np.load(source)))
    body_path="/Worker/CC_Base_Body/CC_Base_Body/CC_Base_Body"
    bind=Usd.Stage.Open(str(run/"human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd"))
    skel=UsdSkel.Skeleton(bind.GetPrimAtPath("/Worker/Worker"))
    cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(bind.GetPrimAtPath("/Worker")),Usd.PrimDefaultPredicate)
    skin=cache.GetSkinningQuery(bind.GetPrimAtPath(body_path))
    idx,w=skin.ComputeJointInfluences()
    weights=np.array(w).reshape(-1,skin.GetNumInfluencesPerComponent())
    dominant=np.array(idx).reshape(weights.shape)[np.arange(len(weights)),weights.argmax(1)]
    order=list(skin.GetJointOrder() or skel.GetJointsAttr().Get())
    names=np.array([str(order[j]).split("/")[-1] for j in dominant])
    mesh=UsdGeom.Mesh(scene.GetPrimAtPath("/World"+body_path))
    A=np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    models={}
    for name in ("pick_object_right","pick_object_right2"):
        prim=original.GetPrimAtPath("/World/"+name+"/Aligned")
        xf=UsdGeom.Xformable(prim)
        tri=triangles(prim)
        scale=np.asarray(xf.ComputeLocalToWorldTransform(0)).T[:3,:3].copy()
        metric=tri@scale.T
        field=o3.t.geometry.RaycastingScene(nthreads=1)
        field.add_triangles(metric.reshape(-1,3).astype("f"),np.arange(metric.size//3,dtype="uint32").reshape(-1,3))
        models[name]=(field,xf,np.linalg.inv(scale),metric.reshape(-1,3))
    camera=np.load(dr/"view/extrinsics.npz")
    def uv(f,pts):
        C=camera['T_camera_cv_from_world'][f]; K=camera['K_fx_fy_cx_cy'][f]
        cp=pts@C[:3,:3].T+C[:3,3]
        return cp[:,:2]/cp[:,2:3]*K[:2]+K[2:]
    groups=[np.flatnonzero(names=="R_"+s+"3") for s in ("Thumb","Index","Mid","Ring","Pinky")]
    ids=np.concatenate(groups); splits=np.cumsum([len(v) for v in groups])[:-1]
    frames=np.unique(np.r_[0,40,70,np.arange(90,316),np.arange(316,456,4),np.arange(456,620),621])
    result={"frames":frames}
    for f in frames:
        pose(int(f))
        p=np.asarray(mesh.GetPointsAttr().Get())[ids]@A[:3,:3].T+A[:3,3]
        for name,(field,xf,inv,vertices) in models.items():
            T=np.asarray(xf.ComputeLocalToWorldTransform(int(f))).T.copy()
            R=T[:3,:3]@inv
            local=(p-T[:3,3])@R
            ds=field.compute_distance(o3.core.Tensor(local.astype("f")),nthreads=1).numpy()
            ds=np.split(ds,splits)
            result.setdefault(name,[]).append([np.min(g)*1000 for g in ds])
            contact=[ps[np.argmin(dd)] for ps,dd in zip(np.split(p,splits),ds)]
            result.setdefault(name+"_uv",[]).append(uv(f,np.array(contact)))
            v=uv(f,vertices@R.T+T[:3,3]);result.setdefault(name+"_box",[]).append([*v.min(0),*v.max(0)])
    np.savez_compressed(output,**result)

if __name__=="__main__":
    inspect(*sys.argv[1:])
