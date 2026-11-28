"""Identify the projected bounds of each authored door/drawer part throughout the official contact interval."""
from fit_surface import *
for k in jobs:
 r=next(r for r in rows if r['key']==k);v=r['recorded_view'];m=r['config']['views'][v]['input'];st=Usd.Stage.Open(m['stage']);e=r['config']['interaction_windows'][0];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));track=read(Path(m['original'])/'scene-check.json')['object_matrix_max_abs'];target=next(n for n in track if 'contact_link' in n);X=UsdGeom.Xformable(st.GetPrimAtPath(target))
 cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz');G=Geometry(run,dict(m,key=k));sc,inv=surface(G,e);out={}
 for child in Usd.PrimRange(st.GetPrimAtPath(target),Usd.TraverseInstanceProxies()):
    if not child.IsA(UsdGeom.Mesh) or 'collis' in str(child.GetPath()):continue
    pts=np.unique(triangles(child).reshape(-1,3),axis=0);xf=UsdGeom.Xformable(child);records=[]
    for f in range(a,b):
        T=np.asarray(xf.ComputeLocalToWorldTransform(f)).T;world=pts@T[:3,:3].T+T[:3,3];C=cam['T_camera_cv_from_world'][f];K=cam['K_fx_fy_cx_cy'][f];p=world@C[:3,:3].T+C[:3,3];uv=p[:,:2]/p[:,2:]*K[:2]+K[2:];records.append([f,np.r_[uv.min(0),uv.max(0)].round(2).tolist()])
    out[child.GetName()]=records
 (root/(k+'.parts.json')).write_text(json.dumps(out))
 print(k,[(name,bounds[len(bounds)//2]) for name,bounds in out.items()])
