"""Check the published USD's actual convex collision approximations in addition to display triangles."""
from fit_surface import *
from scipy.spatial import ConvexHull
for k in jobs:
    r=next(r for r in rows if r['key']==k);m=r['config']['views']['tasks']['input'];s=Usd.Stage.Open(m['stage']);p=s.GetPrimAtPath('/World/Mechanism/instance/contact_link');root_ref=run/'a1-contact-refit-v93';T=np.load(root_ref/'authored-frame.npz')['target_to_world'];inv=np.linalg.inv(T);planes={}
    for q in Usd.PrimRange(p,Usd.TraverseInstanceProxies()):
        if not q.IsA(UsdGeom.Mesh) or q.GetAttribute('physics:approximation').Get()!='convexHull':continue
        xf=inv[0]@np.asarray(UsdGeom.Xformable(q).ComputeLocalToWorldTransform(0)).T;v=np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get())@xf[:3,:3].T+xf[:3,3];planes[q.GetName()]=ConvexHull(v).equations
    sk=Skin(run/'a1-slender-grip/skin-L.npz',prior,'L');src=root/'smooth'/k/'worker.npz';z=np.load(src);g=fk(z['local'],prior['parents'],z['world_transform']);results=[]
    for f in range(len(g)):
        P=sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3]
        depths={n:np.maximum(0,-(P@Q[:,:3].T+Q[:,3]).max(1))*1000 for n,Q in planes.items()}
        results.append({n:dict(peak_mm=round(float(v.max()),3),count_over_2mm=int((v>2).sum())) for n,v in depths.items()})
    (root/(k+'.native-collider.json')).write_text(json.dumps(dict(worker_sha256=sha(src),meshes=list(planes),frames=results)));print({n:round(max(f[n]['peak_mm'] for f in results),2) for n in planes},'onset',results[138])
