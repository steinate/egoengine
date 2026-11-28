"""Identify the exact native Worker triangle hit by calibrated camera rays, and its deformation."""
from fit_surface import *
from pxr import UsdSkel
k='rotate_the_left_hearth_right_arm_counterclockwise';r=next(r for r in rows if r['key']==k)
cam=np.load(run/'a1-camera-release/published'/k/'tasks/extrinsics.npz');f=128;C=cam['T_world_from_camera_cv'][f];K=cam['K_fx_fy_cx_cy'][f]
stage=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'))
cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(stage.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate);skeleton=UsdSkel.Skeleton(stage.GetPrimAtPath('/Worker/Worker'));joints=list(skeleton.GetJointsAttr().Get());inv=np.linalg.inv(np.asarray(skeleton.GetBindTransformsAttr().Get()).transpose(0,2,1))
def anatomy():
 sets=[]
 for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh) or not any(s in str(prim.GetPath()) for s in ('CC_Base_Body','Field_Jacket','V_Neck_Scrub_Shirt')):continue
    mesh=UsdGeom.Mesh(prim);s=cache.GetSkinningQuery(prim);ii,ww=s.ComputeJointInfluences();w=np.asarray(ww).reshape(-1,s.GetNumInfluencesPerComponent());jj=np.array([joints.index(q) for q in s.GetJointOrder() or joints])[np.asarray(ii).reshape(w.shape)]
    G=np.asarray(s.GetGeomBindTransform()).T;p=np.asarray(mesh.GetPointsAttr().Get())@G[:3,:3].T+G[:3,3];loc=((inv[jj,:3,:3]@p[:,None,:,None])[...,0]+inv[jj,:3,3])*.01
    arm=(np.array([any(s in n for s in ['Forearm','Thumb','Index','Mid','Ring','Pinky','Hand','Upperarm']) for n in names])[jj]*w).sum(1)>.26
    c=np.asarray(mesh.GetFaceVertexCountsAttr().Get());ii=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());start=np.cumsum(np.r_[0,c[:-1]]);keep=np.maximum.reduceat(arm[ii],start)
    tri=np.concatenate([np.stack([ii[idx],ii[idx+k],ii[idx+k+1]],1) for k in range(1,c.max()-1) for idx in [start[(c>k+1)&keep]]])
    if len(tri):sets.append((prim.GetName(),tri,loc,w,jj,p*.01))
 return sets
def diagnose(ver):
 z=np.load(run/ver/'smooth'/k/'worker.npz');g=fk(z['local'][[f]],prior['parents'],z['world_transform'])[0];tree=o3.t.geometry.RaycastingScene(nthreads=1);meshes={}
 for name,tri,loc,w,jj,rest in anatomy():
    M=g[jj];v=(((M[:,:,:3,:3]@loc[:,:,:,None])[...,0]+M[:,:,:3,3])*w[:,:,None]).sum(1)
    idx=tree.add_triangles(tensor(v),o3.core.Tensor(np.ascontiguousarray(tri,dtype='uint32')));meshes[idx]=(name,tri,v,jj[np.arange(len(w)),w.argmax(1)],rest)
 uv=np.array([[u,v] for v in [40,110,180,240,310] for u in [40,130,220,320,410,500,600]])
 d=np.c_[(uv-K[2:])/K[:2],np.ones(len(uv))]@C[:3,:3].T;rays=tensor(np.c_[np.tile(C[:3,3],(len(d),1)),d]);ray=tree.cast_rays(rays,nthreads=1)
 print(ver,[(s,np.round(g[names.index(s),:3,3]-C[:3,3],3)) for s in ['Head','R_Upperarm','L_Upperarm'] if s in names])
 for i,(u,v) in enumerate(uv):
    hit=ray['t_hit'].numpy()[i]
    if not np.isfinite(hit):continue
    ix=ray['geometry_ids'].numpy()[i];face=ray['primitive_ids'].numpy()[i];name,tri,pts,dom,rest=meshes[ix];tt=tri[face];length=np.linalg.norm(np.diff(pts[tt],axis=0),axis=1).max()
    print(u,v,str(name),[names[j] for j in dom[tt]],round(float(hit),3),round(float(length),3))
for v in jobs:diagnose(v)
