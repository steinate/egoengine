"""Measure finger/forearm contact against the stationary microwave body, throughout approach and operation."""
from qualification import *
from body_path import mesh_model
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
@lru_cache(20)
def shell(k):
    m=specs[k]['input'];stage=Usd.Stage.Open(m['stage']);root=stage.GetPrimAtPath('/World/Mechanism')
    if not root or not root.IsValid():raise ValueError('stationary microwave root unavailable')
    pieces=[]
    for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh):continue
        mesh=UsdGeom.Mesh(p);name=str(p.GetPath()).lower()
        if any(tag in name for tag in ('contact_link','collis','/food')) or mesh.ComputeVisibility(0)=='invisible' or mesh.ComputePurpose() in ('guide','proxy'):continue
        x=triangles(p).reshape(-1,3);M=np.asarray(mesh.ComputeLocalToWorldTransform(0)).T;pieces.append(x@M[:3,:3].T+M[:3,3])
    if not pieces:raise ValueError('no body mesh after excluding the door')
    P=np.concatenate(pieces);sc=objtree(P,np.arange(len(P)).reshape(-1,3));xf=UsdGeom.Xformable(root)
    T=np.stack([np.asarray(xf.ComputeLocalToWorldTransform(f)).T for f in range(plan[k]['frames'])]);return sc,T[0]@np.linalg.inv(T)
def audit(k,v):
    path=worker_path(k,v);out=HERE/'appliance'/v/(k+'.json')
    if out.is_file() and read(out).get('worker')==sha(path) and read(out).get('schema')==2:return
    sc,M=shell(k);z=np.load(path);gs=fk(z['local'],prior['parents'],z['world_transform']);sides={}
    for s,sk in skins.items():
        tab=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edges=np.unique(np.sort(tab[:,[0,1,1,2,2,0]].reshape(-1,2),1),axis=0);mat=mesh_model(s,'forearm');hand=[];fore=[]
        for f,G in enumerate(gs):
            p=sk.points(G)*.001@M[f,:3,:3].T+M[f,:3,3];sd=sc.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy()
            dep=0.
            if sd.min()<-.001:
                near=edges[np.abs(sd[edges]).min(1)<.020]
                if len(near) and raycross(sc,p,near)>=3:dep=max(0,-1000*float(sd.min()))
            hand.append(dep)
            forearm=(mat@G[:,:3,:].transpose(0,2,1).reshape(-1,3))@M[f,:3,:3].T+M[f,:3,3]
            ds=sc.compute_signed_distance(tensor(forearm[::2]),nthreads=1,nsamples=3).numpy();fore.append(float(np.maximum(0,-ds).max()*1000))
        sides[s]=dict(hand_peak_mm=round(max(hand),2),forearm_inside_peak_mm=round(max(fore),2),hand_shell=spans(np.asarray(hand)>4,3),forearm_shell=spans(np.asarray(fore)>9,3),hand_deep_frames=np.flatnonzero(np.asarray(hand)>9).tolist(),forearm_deep_frames=np.flatnonzero(np.asarray(fore)>14).tolist())
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(schema=2,key=k,worker=sha(path),variant=v,sides=sides),ensure_ascii=False));print(k,v,sides,flush=True)
def safe(job):
    try:audit(*job)
    except Exception:(HERE/(job[0]+'.appliance-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=[k for k in plan if 'microwave' in k and not plan[k]['freeze']]
    vs=['overnight_contact','overnight_surface','overnight_free_reach','overnight_polish','overnight_registered','overnight_bounded_body','overnight_tail','overnight_joint']
    jobs=[(k,v) for k in keys for v in [plan[k]['variant'],*vs] if worker_path(k,v).is_file()]
    with ProcessPoolExecutor(5) as pool:list(pool.map(safe,jobs))
