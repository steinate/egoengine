"""Choose a native finger pose on an accessible moving door surface with room for the whole hand."""
from appliance import shell, audit
from material_grasp import material
from qualification import *
from lock import realize, fingers, ease, R
from scipy.ndimage import gaussian_filter1d
from concurrent.futures import ProcessPoolExecutor

V = 'overnight_cavity'

def move(points, frame):
    return points @ frame[:3,:3].T + frame[:3,3]

def trial(k):
    source = plan[k]['variant']
    if source in ('outward_push','registered_drawer') or 'microwave' not in k:
        return
    obs = HERE/'appliance'/source/(k+'.json')
    if not obs.exists():
        audit(k, source)
    current = read(obs)
    if not any(i['hand_shell'] or i['forearm_shell'] for i in current['sides'].values()):
        candidates = list((HERE/'scores').glob('overnight*/'+k+'.json'))
        if any(not read(c)['geometry_reasons'] and max(read(c)['world_accel_p99'].values()) < 12 for c in candidates):
            return
    versions = [v for v in (source,'overnight_contact','overnight_material','overnight_polish','overnight_finger_track','overnight_free_reach','overnight_balance') if worker_path(k,v).is_file()]
    banks = {}
    for v in versions:
        z=dict(np.load(worker_path(k,v)))
        banks[v]=(z['local'],fk(z['local'],prior['parents'],z['world_transform']))
    x=banks[source][0].copy()
    row=specs[k]; geo=Geometry(run,dict(row['input'],key=k)); body,body_x=shell(k)
    n=len(x); fr=np.arange(n); steps=[]
    for j,e in enumerate(row['windows']):
        s=e['side'][0].upper(); sk=skins[s]; wr=names.index(s+'_Hand')
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));mid=(a+b)//2
        targ=target_for(geo,e,z);tree,inv=targ(mid)
        T=material(geo,e,z);H=T@np.linalg.inv(T[mid]);cut=np.unique(np.linspace(a,b-1,7).astype(int))
        mode=response(k,e);js=[names.index(s+'_'+finger+str(ix)) for finger in DIGITS for ix in (1,2,3)]
        ids=np.unique(np.r_[np.arange(len(sk.coef))[::9],np.concatenate([d[::4] for d in sk.tip])])
        tips=[np.flatnonzero(np.isin(ids,ii)) for ii in sk.tip]
        best=None
        for v,(xx,gg) in banks.items():
            for seed in np.unique(np.linspace(a,b-1,5).astype(int)):
                P=sk.points(gg[seed])*.001
                if crossings(P*1000,sk,gg[seed],s):continue
                P=move(P,np.linalg.inv(H[seed])); pts=P[ids];palm=move(gg[seed,wr,:3,3],np.linalg.inv(H[seed]))
                nearest=tree.compute_closest_points(tensor(move(pts,inv)),nthreads=1)
                closest=move(nearest['points'].numpy(),np.linalg.inv(inv))
                padids=np.concatenate(tips)
                i=padids[np.linalg.norm(pts[padids]-closest[padids],axis=1).argmin()]
                anchor=closest[i];normal=nearest['primitive_normals'].numpy()[i] @ inv[:3,:3];normal*=np.sign(normal@(pts[i]-anchor)) or 1
                up=np.eye(3)[2];right=unit(np.cross(up,normal))
                if np.linalg.norm(right)<.5:right=unit(np.cross(np.eye(3)[0],normal))
                up=unit(np.cross(normal,right))
                # Slide along the door, rotate about a measured pad, and search both loaded surface normals.
                grid=np.array([(h,w,d,t) for h in (-.062,-.029,0,.029,.062) for w in (-.077,-.035,0,.035,.077) for d in (-.002,0,.002) for t in (-30,0,30)])
                Q=R.from_rotvec(np.deg2rad(grid[:,3,None])*normal).as_matrix()
                off=grid[:,0,None]*up+grid[:,1,None]*right+grid[:,2,None]*normal
                pt=(pts-anchor)@Q.transpose(0,2,1)+anchor+off[:,None]
                local=pt@inv[:3,:3].T+inv[:3,3]
                ds=tree.compute_signed_distance(tensor(local.reshape(-1,3)),nthreads=1,nsamples=3).numpy().reshape(pt.shape[:2])
                count=np.column_stack([(abs(ds[:,t])<.0033).sum(1)>=2 for t in tips])
                opp=count[:,0]&np.any(count[:,1:],axis=1)
                score=260*np.maximum(0,-ds.min(1)*1000-1.6)**2+900*np.maximum(0,2-count.sum(1))**2
                if mode!='push':score+=1100*(~opp)
                score+=.001*np.sum((off*1000)**2,axis=1)+.0012*grid[:,3]**2
                for f in cut:
                    F=body_x[f]@H[f];bp=pt@F[:3,:3].T+F[:3,3]
                    dist=body.compute_signed_distance(tensor(bp.reshape(-1,3)),nthreads=1,nsamples=3).numpy().reshape(pt.shape[:2])*1000
                    score+=50*np.maximum(0,1.2-dist.min(1))**2
                    world=pt@H[f,:3,:3].T+H[f,:3,3]
                    corners=tables[k].get('corners')
                    if corners:
                        c=np.asarray(corners);eq=ConvexHull(c[:,:2]).equations
                        depth=np.minimum(-(world[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),np.median(c[:,2])-world[:,:,2])
                        score+=45*np.maximum(0,depth.max(1)*1000-2.)**2
                for h in np.argsort(score)[:3]:
                    full=(P-anchor)@Q[h].T+anchor+off[h]
                    ct,pa,gap=contact(full*1000,sk,tree,inv,mode)
                    cost=score[h]+1800*int(not (pa>=2 if mode=='push' else ct))
                    for f in cut:
                        p=move(full,body_x[f]@H[f])
                        cost+=60*max(0,1.-1000*float(body.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy().min()))**2
                    if best is None or cost<best[0]:
                        ref=np.linalg.inv(H[seed])@gg[seed,wr];ref[:3,:3]=Q[h]@ref[:3,:3];ref[:3,3]=Q[h]@(palm-anchor)+anchor+off[h]
                        best=(float(cost),ref,xx[seed,js,:3,:3],v,int(seed),grid[h].tolist())
        if best is None:raise RuntimeError('no uncrossed source pose for '+k)
        cost,ref,rot,variant,seed,knobs=best
        G=fk(x,prior['parents'],z['world_transform']);W=G[:,wr];goal=H@ref;D=np.linalg.solve(W,goal);D[:a]=D[a];D[b:]=D[b-1]
        w=ease((fr-a+22)/22)*ease((b+21-fr)/22)
        dest=W.copy();dest[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(w[:,None]*R.from_matrix(D[:,:3,:3]).as_rotvec()).as_matrix()
        dest[:,:3,3]+=(W[:,:3,:3]@(w[:,None]*D[:,:3,3])[:,:,None])[:,:,0]
        realize(x,G,s,dest);fingers(x,js,rot,w)
        steps.append(dict(event=j,donor=variant,donor_sha256=sha(worker_path(k,variant)),frame=seed,material_frame=ref.tolist(),parameters=knobs,cost=cost))
    d=folder/V/k;d.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(d/'worker.npz',**dict(z,local=x))
    (d/'config.json').write_text(json.dumps(dict(key=k,parent=source,parent_sha256=sha(worker_path(k,source)),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),events=steps)))
    evaluate(k,V);assess((V,k));audit(k,V);print(k,summarize(k,V)['geometry_reasons'],flush=True)

def safe(k):
    try:trial(k)
    except Exception:(HERE/(k+'.cavity-error')).write_text(traceback.format_exc())

if __name__=='__main__':
    keys=['close_the_microwave_left_arm_part1','open_the_microwave_left_arm_part1','heat_the_food_in_the_microwave','close_the_microwave_right_arm','open_the_microwave_from_scratch']
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,keys))
