"""Test if native fingertip and palm contacts can support a free object's gravity wrench at sampled frames."""
from qualification import *
from mesh_parts import extract,target_id
from scipy.optimize import linprog
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
def try_support(tree,M,G,s,com,scale,gravity):
    clouds=[]
    for side in s:
        sk=skins[side];verts=sk.points(G)*.001@M[:3,:3].T+M[:3,3]
        ixp=np.setdiff1d(np.arange(len(verts)),np.concatenate(sk.digit))
        for ids in [*sk.tip,ixp[::2]]:
            if not len(ids):continue
            v=verts[ids]
            res=tree.compute_closest_points(tensor(v),nthreads=1)
            surf=res['points'].numpy();nr=res['primitive_normals'].numpy();dv=v-surf
            dist=np.linalg.norm(dv,axis=1);keep=(dist<=.0035)&(dist>.00005)
            if keep.sum()<3:continue
            good=np.flatnonzero(keep);sd=tree.compute_signed_distance(tensor(v[good]),nthreads=1,nsamples=3).numpy()
            good=good[sd>=-.0005];n=nr*np.sign((dv*nr).sum(1,keepdims=True))
            # Distinct coherent patches can supply contact forces in different directions.
            while len(good)>=3 and len(clouds)<30:
                j=good[np.argmin(abs(dist[good]-.001))];local=(np.linalg.norm(surf[good]-surf[j],axis=1)<.012)&(n[good]@n[j]>.82);patch=good[local];good=good[~local]
                if len(patch)>=3 and np.ptp(surf[patch],axis=0).max()>.0015:clouds.append((surf[patch].mean(0),-unit(n[patch].mean(0))))
    if not clouds:return [None,None]
    pos=np.stack([p for p,n in clouds]);axis=np.stack([n for p,n in clouds])
    tangent=unit(np.cross(axis,np.eye(3)[abs(axis).argmin(1)]));b=np.cross(axis,tangent);th=np.arange(8)*np.pi/4
    result=[]
    for mu in [.45,.8]:
        dirs=axis[:,None]+mu*(np.cos(th)[None,:,None]*tangent[:,None]+np.sin(th)[None,:,None]*b[:,None])
        forces=dirs.reshape(-1,3);torques=np.cross((pos[:,None]-com)/scale,dirs).reshape(-1,3)
        A=np.concatenate([forces,torques],1).T;y=np.r_[gravity,[0.,0.,0.]]
        # Objective is total compressive force in multiples of object weight.
        qp=linprog(np.ones(len(forces)),A_ub=np.r_[A,-A],b_ub=np.r_[y,-y]+[.025,.025,.025,.015,.015,.015]*2,bounds=(0,None),method='highs')
        result.append(round(float(qp.fun),3) if qp.success else None)
    return result
def run_one(job):
    k,v=job;row=specs[k];out=HERE/'wrench'/v/(k+'.json');src=worker_path(k,v)
    if not src.exists():return
    sig=sha(src)
    if out.exists() and read(out).get('worker')==sig and read(out).get('schema')==2 and (not any(e.get('mode')=='food' for e in row['windows']) or read(out).get('food_checked')):return
    z=np.load(src);gs=fk(z['local'],prior['parents'],z['world_transform']);events=[]
    for j,e in enumerate(row['windows']):
        if plan[k]['group']=='关节机构操作' and e.get('mode')!='food':continue
        if not target_id(e) or e.get('vertex') is not None or e.get('mode') in ('push','press'):continue
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
        try:
            tri,T=extract(k,j);sc=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));inv=np.linalg.inv(T)
            vertices=tri.reshape(-1,3);span=np.ptp(vertices,axis=0);size=np.linalg.norm(span)
            if size<.004:continue
            # Collision meshes can be open. Use the bounding-box center as a documented mass-center approximation.
            com=(vertices.min(0)+vertices.max(0))*.5;sample=np.unique(np.linspace(a,b-1,min(31,b-a)).astype(int));ans=[]
            # Restrict the gravity experiment to samples where the object clears the support table.
            corners=tables[k].get('corners')
            if not corners:continue
            table_z=float(np.median(np.asarray(corners)[:,2]))
            alt=(vertices@T[sample,:3,:3].transpose(0,2,1))[:,:,2].min(1)+T[sample,2,3]
            sample=sample[alt>table_z+.005]
            if not len(sample):continue
            for f in sample:
                sides=list(dict.fromkeys(ee['side'][0].upper() for ee in row['windows'] if target_id(ee)==target_id(e) and ee.get('start',ee.get('begin'))<=f<ee.get('end_exclusive',ee.get('end'))))
                sol=try_support(sc,inv[f],gs[f],sides,com,size,unit(T[f,2,:3]));ans.append(sol)
            tested=len(ans);stable=[sum(r[i] is not None and r[i]<=8 for r in ans) for i in range(2)]
            events.append(dict(event=j,object=target_id(e),frame_indices=sample.tolist(),load_multiples=ans,stable=stable,tested=tested))
        except Exception as ex:events.append(dict(event=j,error=str(ex)))
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(dict(schema=2,food_checked=any(e.get('mode')=='food' for e in row['windows']),key=k,variant=v,worker=sig,center_of_mass='CAD bounding-box midpoint',mu=[.45,.8],load_limit_object_weights=8,events=events)));tmp.replace(out)
def safe(job):
    try:run_one(job)
    except Exception:(HERE/(job[0]+'.wrench-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=[k for k,r in plan.items() if not r['freeze'] and any(e.get('object') for e in specs[k]['windows'])]
    jobs=[(k,plan[k]['variant']) for k in keys]
    jobs += [(p.parent.name,p.parent.parent.name) for p in (HERE/'media').glob('*/*/verified.json') if p.parent.name in keys]
    jobs += [(k,'overnight_patch') for k in keys if worker_path(k,'overnight_patch').is_file()]
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,dict.fromkeys(jobs)))
