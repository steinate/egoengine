"""Pose the native Worker skin in an existing Isaac stage."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdSkel,Vt,Gf,Sdf

def bind_worker(run,scene,data):
    local=data["local"];count=len(local)
    root=run/'task-pairs/hang_cup/seed-43-explicit/human/skin-cache'
    bind=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'))
    sk=UsdSkel.Skeleton(bind.GetPrimAtPath('/Worker/Worker'))
    ani=UsdSkel.Animation.Define(bind,'/Worker/FramePose')
    joints=sk.GetJointsAttr().Get();ani.CreateJointsAttr(joints);ani.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1.)]*len(joints)))
    translations=ani.CreateTranslationsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local[0,:,:3,3]*100)))
    rotations=ani.CreateRotationsAttr(Vt.QuatfArray([Gf.Quatf(1.)]*len(joints)))
    for p in [sk.GetPrim(),bind.GetPrimAtPath('/Worker')]:
        UsdSkel.BindingAPI.Apply(p).CreateAnimationSourceRel().SetTargets([ani.GetPath()])
    cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(bind.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate)
    query=cache.GetSkelQuery(sk);w=data['world_transform'].copy();w[:3,:3]*=.01
    av=UsdGeom.Xform.Define(scene,'/World/Worker');av.AddTransformOp().Set(Gf.Matrix4d(w.T.tolist()))
    av.GetPrim().GetReferences().AddReference(str(root/'visual-template.usdc'),'/Worker')
    meshes=[]
    for path in json.loads((root/'manifest.json').read_text())['mesh_paths']:
        old=bind.GetPrimAtPath(path);m=UsdGeom.Mesh(old);out=UsdGeom.Mesh(scene.GetPrimAtPath('/World'+path))
        if not any(s in path for s in ['CC_Base_Body','Field_Jacket','V_Neck_Scrub_Shirt']):
            out.MakeInvisible();continue
        skin=cache.GetSkinningQuery(old);idx,weights=skin.ComputeJointInfluences();num=skin.GetNumInfluencesPerComponent()
        order=list(skin.GetJointOrder() or joints);bones=np.asarray([any(x in str(j).split('/')[-1] for x in ['Upperarm','Forearm','Thumb','Index','Mid','Ring','Pinky','Hand']) for j in order])
        arm=(bones[np.array(idx).reshape(-1,num)]*np.array(weights).reshape(-1,num)).sum(1)>.26
        ii=np.array(m.GetFaceVertexIndicesAttr().Get(),copy=True);nn=np.asarray(m.GetFaceVertexCountsAttr().Get());start=np.cumsum(np.r_[0,nn[:-1]])
        keep=np.maximum.reduceat(arm[ii],start)
        mask=np.repeat(~keep,nn);ii[mask]=np.repeat(ii[start],nn)[mask];out.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(ii.astype('i4')))
        triangles=[]
        for k in range(1,nn.max()-1):
            b=start[(nn>k+1)&keep];triangles.append(np.stack([ii[b],ii[b+k],ii[b+k+1]],1))
        tri=np.concatenate(triangles)
        if not len(tri):
            out.MakeInvisible();continue
        mat=np.array(UsdGeom.Xformable(sk.GetPrim()).ComputeLocalToWorldTransform(0)*UsdGeom.Xformable(old).ComputeLocalToWorldTransform(0).GetInverse())
        out.SetNormalsInterpolation('vertex')
        meshes.append((skin,m.GetPointsAttr().Get(),out,mat,tri))
    qs=Rotation.from_matrix(local[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(count,len(joints),4)
    def pose(i, source_stage=bind):
        with Sdf.ChangeBlock():
            rotations.Set(Vt.QuatfArray([Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))) for q in qs[i]]))
            translations.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local[i,:,:3,3]*100)))
        transforms=query.ComputeSkinningTransforms()
        assert np.max(np.abs(np.asarray(transforms)-np.eye(4)))>1, "Worker skinning returned rest pose"
        with Sdf.ChangeBlock():
            for skin,points,out,mat,tri in meshes:
                v=Vt.Vec3fArray(points);assert skin.ComputeSkinnedPoints(transforms,v)
                v=np.asarray(v)@mat[:3,:3]+mat[3,:3];faces=v[tri];fn=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
                normals=np.stack([np.bincount(tri.T.ravel(),np.tile(fn[:,j],3),minlength=len(v)) for j in range(3)],1)
                normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-10)
                out.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v.astype('f4')));out.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype('f4')))
                out.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([v.min(0),v.max(0)],dtype='f4')))
    return pose
