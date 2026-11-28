"""Check where a native jacket sleeve can end outside the recorded view."""
from fold_data import *
from worker_skin import bind_worker
from pxr import UsdSkel
k=sys.argv[1];dr=folder/'TZ2'/'tasks'/k;m=json.loads((dr/'input.json').read_text());st=Usd.Stage.Open(m['stage']);st.SetEditTarget(st.GetSessionLayer());d=dict(np.load(m['worker']));pose=bind_worker(run,st,d,full_body=True)
bind=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'));sk=UsdSkel.Skeleton(bind.GetPrimAtPath('/Worker/Worker'));j=[str(n).split('/')[-1] for n in sk.GetJointsAttr().Get()];b=np.array(sk.GetBindTransformsAttr().Get());s,e=[b[j.index('L_'+n),3,:3] for n in ['Upperarm','Forearm']]
mesh=next(UsdGeom.Mesh(p) for p in Usd.PrimRange(bind.GetPrimAtPath('/Worker')) if p.IsA(UsdGeom.Mesh) and 'Field_Jacket' in str(p.GetPath()));out=UsdGeom.Mesh(st.GetPrimAtPath('/World'+str(mesh.GetPath())));v=np.array(mesh.GetPointsAttr().Get());axis=(e-s);level=(v-s)@axis/(axis@axis);f=np.array(mesh.GetFaceVertexIndicesAttr().Get());c=np.array(mesh.GetFaceVertexCountsAttr().Get());starts=np.cumsum(np.r_[0,c[:-1]]);U=np.array(out.ComputeLocalToWorldTransform(0)).T;z=np.load(dr/'extrinsics.npz');T=z['T_camera_cv_from_world'];K=z['K_fx_fy_cx_cy'];levels=[-.6,-.4,-.2,0,.1,.2,.3,.4,.55,.7,.85,1]
bands=[]
for l in levels:
 mask=(np.minimum.reduceat(level[f],starts)<l)&(np.maximum.reduceat(level[f],starts)>=l);ids=np.unique(f[np.repeat(mask,c)]);bands.append(ids)
hits=[[] for a in levels]
for i in range(0,len(T),5):
 pose(i);X=T[i]@U;p=np.array(out.GetPointsAttr().Get())@X[:3,:3].T+X[:3,3]
 for n,ids in enumerate(bands):
    pts=p[ids];uv=pts[:,:2]/np.maximum(.0001,pts[:,2:])*K[i,:2]+K[i,2:];visible=(pts[:,2]>.015)&(uv[:,0]>-2)&(uv[:,0]<642)&(uv[:,1]>-2)&(uv[:,1]<362)
    if visible.any():hits[n].append(i)
print(k,[(l,len(t),[g.tolist()[::max(1,len(g)-1)] for g in np.split(t,np.flatnonzero(np.diff(t)>5)+1) if len(g)]) for l,t in zip(levels,hits)])
