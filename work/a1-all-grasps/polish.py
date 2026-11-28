"""Repair approach penetration, idle table clearance and residual finger collisions."""
from lock import *
from accept import check
from scipy.ndimage import distance_transform_edt
from joints import limits
def count(m):return sum(b-a+1 for a,b in m)
def score(k,v):
    try:
        g=read(folder/'gates'/v/(k+'.json'));r=read(folder/v/(k+'.json'))
        return sum(len(e['missing_patch' if e['action']=='push' else 'missing_opposition']) for e in r['events'])*4+sum(map(len,r['cross'].values()))+sum(count(z['penetration']) for z in g['events'])*.65+sum(count(v) for v in g['table'].values())*.25+g['joints']['frames']*.15
    except FileNotFoundError:return np.inf
def smooth_offset(offset,sigma=3):
    # A short symmetric envelope clears the entry and recovery between keyframes.
    return gaussian_filter1d(offset,sigma,axis=0,mode='nearest')
def polish(k):
    if any(not check(k,v) for v in ('before','locked','after','refined')):return
    row=specs[k];v=min(('after','locked','refined'),key=lambda v:score(k,v));base=folder/('candidate' if v=='after' else v)/k
    z=dict(np.load(base/'worker.npz'));x=z['local'].copy();cfg=read(base/'config.json');n=len(x);grid=np.arange(n)
    gate=read(folder/'gates'/v/(k+'.json'));review=read(folder/v/(k+'.json'));geo=Geometry(run,dict(row['input'],key=k))
    rec=[]
    for s,sk in skins.items():
        wr=names.index(s+'_Hand');joints=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        events=[(i,e) for i,e in enumerate(row['windows']) if e['side'][0].upper()==s]
        active=np.zeros(n,bool)
        for j,e in events:active[e.get('start',e.get('begin')):e.get('end_exclusive',e.get('end'))]=True
        for i,e in events:
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
            tree_at=target_for(geo,e,z);vv=gate['events'][i]['penetration']
            if vv and 'vertex' not in e:
                # A free-space detour has zero weight at established contact.
                for it in range(3):
                    g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr].copy();delta=np.zeros((n,3))
                    for f in range(max(0,a-22),min(n,b)):
                        if f>=a and not any(lo<=f<=hi for lo,hi in vv):continue
                        tree,M=tree_at(f);p=sk.points(g[f])*.001@M[:3,:3].T+M[:3,3];vv0=tree.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy();ind=np.argsort(vv0)[:12]
                        if vv0[ind[0]]>-.001:continue
                        q=tree.compute_closest_points(tensor(p[ind]),nthreads=1)['points'].numpy()
                        move=unit((q-p[ind]).mean(0))@M[:3,:3]*min(.023,max(.002,-float(vv0[ind[0]])+.001))
                        delta[f]=move
                    if not np.any(delta):break
                    ds=smooth_offset(delta,1.5);ds[active & (np.linalg.norm(delta,axis=1)==0)]=0
                    W[:,:3,3]+=ds;realize(x,g,s,W)
                rec.append(dict(side=s,event=i,approach=True))
        corners=tables[k].get('corners')
        if corners is not None and len(corners) and gate['table'].get(s):
            corners=np.asarray(corners);eq=ConvexHull(corners[:,:2]).equations
            for it in range(3):
                g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr].copy();height=np.zeros(n)
                for f,G in enumerate(g):
                    p=sk.points(G)*.001;inside=(p[:,:2]@eq[:,:2].T+eq[:,2]).max(1)<-.002
                    if inside.any():height[f]=max(0,np.median(corners[:,2])+.001-p[inside,2].min())
                if height.max()<.003:break
                # Raising a supporting hand would detach it from the recorded material.
                # Only move the unoccupied hand and the lead-in/release phases here.
                height[active]=0;h=gaussian_filter1d(maximum_filter1d(height,7),2)
                h*=np.minimum(1,distance_transform_edt(~active)/6) if active.any() else 1
                W[:,2,3]+=h.clip(0,.10);realize(x,g,s,W)
            rec.append(dict(side=s,table_clearance=True))
        for it in range(6):
            g=fk(x,prior['parents'],z['world_transform']);bad=np.array([bool(crossings(sk.points(G),sk,G,s)) for G in g])
            if not bad.any():break
            if bad.all():ref=prior['rest'][joints,:3,:3]
            else:
                nearest=distance_transform_edt(bad,return_distances=False,return_indices=True)[0]
                ref=x[nearest][:,joints,:3,:3]
            w=np.maximum(bad.astype(float),gaussian_filter1d(maximum_filter1d(bad.astype(float),5),1.7))
            fingers(x,joints,ref,w)
        # Elbow rotation around the shoulder/wrist line preserves wrist pose
        # whilst correcting otherwise excessive native forearm or wrist angles.
        g=fk(x,prior['parents'],z['world_transform']);sh,el=[names.index(s+'_'+b) for b in ('Upperarm','Forearm')]
        js=[sh,el,wr];rest=prior['rest'][js,:3,:3]
        bounds=np.deg2rad([limits(names[j])[0] for j in js]);world=g[:,js,:3,:3]
        a=unit(g[:,wr,:3,3]-g[:,sh,:3,3]);best=np.full(n,np.inf);chosen=np.zeros(n)
        for degrees in [0,*[v for t in range(3,55,3) for v in (t,-t)]]:
            Q=R.from_rotvec(a*np.deg2rad(degrees)).as_matrix();uu=Q@world[:,0];ff=Q@world[:,1]
            loc=np.stack([g[:,prior['parents'][sh],:3,:3].transpose(0,2,1)@uu,uu.transpose(0,2,1)@ff,ff.transpose(0,2,1)@world[:,2]],1)
            exc=np.maximum(0,R.from_matrix((rest.transpose(0,2,1)@loc).reshape(-1,3,3)).magnitude().reshape(n,3)-bounds)
            sc=np.sum(exc**2,axis=1)*100000+.0004*degrees**2
            valid=sc<best;chosen[valid]=degrees;best=np.minimum(best,sc)
        angle=gaussian_filter1d(chosen,1.5);Q=R.from_rotvec(a*np.deg2rad(angle[:,None])).as_matrix();uu=Q@world[:,0];ff=Q@world[:,1]
        x[:,sh,:3,:3]=g[:,prior['parents'][sh],:3,:3].transpose(0,2,1)@uu
        x[:,el,:3,:3]=uu.transpose(0,2,1)@ff;x[:,wr,:3,:3]=ff.transpose(0,2,1)@world[:,2]
    out=folder/'polished'/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    cfg.update(polish_recipe=rec,polish_parent=v,polish_solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'))
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print(k,flush=True)
def safe_polish(k):
    try:polish(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(safe_polish,args or [k for k in specs if not k.startswith('pour_')]))
