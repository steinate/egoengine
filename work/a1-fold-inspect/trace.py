"""Attribute pixels from the garment replays to native Worker mesh faces."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
base=Path('/vepfs/public/pengjiaqi/interndata-human-pair')
sys.path.insert(0,str(base/'runtime41/kit/exts/omni.usd.libs'))
from pxr import Usd,UsdSkel,UsdGeom,Vt,Gf,Sdf
folder=Path(__file__).parent
bind=Usd.Stage.Open(str(base/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'));sk=UsdSkel.Skeleton(bind.GetPrimAtPath('/Worker/Worker'));ani=UsdSkel.Animation.Define(bind,'/Worker/FoldDiagnostic')
joints=sk.GetJointsAttr().Get();ani.CreateJointsAttr(joints);ani.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1)]*len(joints)));tr=ani.CreateTranslationsAttr();rot=ani.CreateRotationsAttr();tr.Set(Vt.Vec3fArray([Gf.Vec3f(0.)]*len(joints)));rot.Set(Vt.QuatfArray([Gf.Quatf(1.)]*len(joints)))
for p in [sk.GetPrim(),bind.GetPrimAtPath('/Worker')]:UsdSkel.BindingAPI.Apply(p).CreateAnimationSourceRel().SetTargets([ani.GetPath()])
cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(bind.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate);query=cache.GetSkelQuery(sk)
mesh=[]
for prim in bind.Traverse():
 if not prim.IsA(UsdGeom.Mesh) or not any(t in str(prim.GetPath()) for t in ['CC_Base_Body','Field_Jacket','V_Neck_Scrub_Shirt']):continue
 m=UsdGeom.Mesh(prim);skin=cache.GetSkinningQuery(prim);idx,weight=skin.ComputeJointInfluences();n=skin.GetNumInfluencesPerComponent();w=np.array(weight).reshape(-1,n);ids=np.array(idx).reshape(-1,n);names=np.array([str(j).split('/')[-1] for j in (skin.GetJointOrder() or joints)]);dom=names[ids[np.arange(len(ids)),w.argmax(1)]];ii=np.array(m.GetFaceVertexIndicesAttr().Get());nn=np.array(m.GetFaceVertexCountsAttr().Get());start=np.cumsum(np.r_[0,nn[:-1]]);tri=[];masks=[];basebones=['Forearm','Thumb','Index','Mid','Ring','Pinky','Hand']
 def weighted(parts,threshold,side=''):
  return (np.asarray([j.startswith(side) and any(x in j for x in parts) for j in names])[ids]*w).sum(1)>threshold
 for arm in (weighted(basebones+['Upperarm'],.26),weighted(basebones,.55,'L_')|weighted(basebones+['Upperarm'],.26,'R_')):
  keep=np.maximum.reduceat(arm[ii],start);masks.append(np.concatenate([keep[nn>k+1] for k in range(1,nn.max()-1)]))
 for k in range(1,nn.max()-1):
  b=start[nn>k+1];tri.append(np.stack([ii[b],ii[b+k],ii[b+k+1]],1))
 mesh.append((prim.GetName(),skin,m.GetPointsAttr().Get(),np.concatenate(tri),masks,dom))
cam=np.load(folder/'extrinsics.npz')
for k in ['fold_short_pants','fold_short_shirts']:
 d=np.load(folder/(k+'.npz'));w=d['world_transform'];rows=[]
 for frame in [0,110,300,620,1000,1199]:
  l=d['local'][frame];q=Rotation.from_matrix(l[:,:3,:3]).as_quat();rot.Set(Vt.QuatfArray([Gf.Quatf(float(a[3]),Gf.Vec3f(*map(float,a[:3]))) for a in q]));tr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(l[:,:3,3]*100)));ts=query.ComputeSkinningTransforms();view=cam['T_camera_cv_from_world'][frame];K=cam['K_fx_fy_cx_cy'][frame];hits={}
  for label,skin,v,tri,mask,dom in mesh:
   verts=Vt.Vec3fArray(v);assert skin.ComputeSkinnedPoints(ts,verts);x=(np.asarray(verts)*.01)@w[:3,:3].T+w[:3,3];p=x@view[:3,:3].T+view[:3,3]
   a,b,c=p[tri].transpose(1,0,2);ab=b-a;ac=c-a;tvec=-a;qn=np.cross(tvec,ab);num=(ac*qn).sum(1)
   for xx,yy in [(x,y) for x in (8,24,48,72,96,120) for y in (58,85,104,121,144,165,190,216)]:
    ray=np.array([(xx+.5-K[2])/K[0],(yy+.5-K[3])/K[1],1.]);P=np.cross(ray,ac);det=(ab*P).sum(1);inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-12);u=(tvec*P).sum(1)*inv;v2=qn@ray*inv;t=num*inv;valid=(u>=0)&(v2>=0)&(u+v2<=1)&(t>=.015)&(abs(det)>1e-12)
    for mode,ok in enumerate(mask):
     ix=np.flatnonzero(valid&ok)
     if not len(ix):continue
     i=ix[t[ix].argmin()];key=f'{xx},{yy},{mode}';old=hits.get(key);val=round(float(t[i])*1000,3)
     if not old or val<old[0]:hits[key]=[val,label,list(dom[tri[i]])]
  rows.append(dict(frame=frame,hits=hits))
 (folder/(k+'-trace.json')).write_text(json.dumps(rows))
