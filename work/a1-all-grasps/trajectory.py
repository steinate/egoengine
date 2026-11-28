"""Choose a free approach route and maintain contact with small object-frame wrist adjustments."""
from finalfit import *
def rate(k,v):
    try:
        c=read(folder/v/(k+'.json'));g=read(folder/'gates'/v/(k+'.json'))
        op=sum(len(getbad(e)) for e in c['events'])
        return 9*op+20*sum(map(len,c['cross'].values()))+sum(count(e['penetration']) for e in g['events'])+sum(count(a) for a in g['table'].values())*.55+.18*g['joints']['frames']
    except FileNotFoundError:return np.inf
def field_cost(tree,M,P,offsets,sk,mode):
    # offsets in world mm. Full fingertip sample, measured patch opposition,
    # actual skin-to-target distance and local target penetration.
    keep=np.unique(np.r_[np.arange(0,len(P),6),np.concatenate(sk.tip)])
    pads=[np.flatnonzero(np.isin(keep,ii)) for ii in sk.tip]
    p=(P[keep]*.001@M[:3,:3].T+M[:3,3])[None]+(offsets*.001@M[:3,:3].T)[:,None]
    df=tree.compute_closest_points(tensor(p.reshape(-1,3)),nthreads=1);q=df['points'].numpy().reshape(p.shape);ns=df['primitive_normals'].numpy().reshape(p.shape)
    dist=np.linalg.norm(p-q,axis=2)*1000
    ns*=np.where(((p-q)*ns).sum(2,keepdims=True)<0,-1,1)
    if mode=='cloth pinch':depth=np.zeros(len(p))
    else:depth=np.maximum(0,-1000*tree.compute_signed_distance(tensor(p.reshape(-1,3)),nthreads=1,nsamples=3).numpy().reshape(dist.shape).min(1))
    gap=[];normal=[];pts=[];size=[]
    for pad in pads:
        dd=dist[:,pad];jj=np.arange(len(p));reps=pad[abs(dd-1.2).argmin(1)]
        normal.append(ns[jj,reps]);pts.append(q[jj,reps])
        near=dd<=3.5;qq=q[:,pad];qmax=np.where(near[:,:,None],qq,-np.inf).max(1);qmin=np.where(near[:,:,None],qq,np.inf).min(1)
        size.append((near.sum(1)>=3)&((qmax-qmin).max(1)>.0015))
        gap.append(np.partition(dd,2,axis=1)[:,2])
    gap=np.stack(gap,1);ok=np.stack(size,1);norm=np.stack(normal,1);pts=np.stack(pts,1);u=unit(pts[:,1:]-pts[:,:1])
    cosine=(norm[:,:1]*norm[:,1:]).sum(2);support=(cosine<-.30)&ok[:,:1]&ok[:,1:]
    if mode!='cloth pinch':support&=((u*norm[:,:1]).sum(2)<-.1)&((u*norm[:,1:]).sum(2)>.1)
    if mode=='free':return 50*np.maximum(0,depth-.4)**2
    if mode=='push':return 50*np.maximum(0,depth-.4)**2+np.minimum(100,gap.min(1))**2+120*(~ok.any(1))
    return 50*np.maximum(0,depth-.4)**2+np.minimum(100,gap[:,0])**2+np.minimum(100,gap[:,1:].min(1))**2+240*(~support.any(1))
def repair(k):
    variants=('before','after','locked','refined','polished','finalfit')
    if any(not check(k,v) for v in variants):return
    v=min((v for v in variants if v!='before'),key=lambda variant:rate(k,variant));row=specs[k];base=folder/('candidate' if v=='after' else v)/k
    z=dict(np.load(base/'worker.npz'));cfg=read(base/'config.json');x=z['local'].copy();n=len(x);grid=np.arange(n)
    geo=Geometry(run,dict(row['input'],key=k));gate=read(folder/'gates'/v/(k+'.json'));c=read(folder/v/(k+'.json'));recipe=[]
    dirs=np.r_[np.zeros((1,3)),unit(np.array([a for a in product((-1,0,1),repeat=3) if a!=(0,0,0)]))]
    for s,sk in skins.items():
        wr=names.index(s+'_Hand');joints=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        for j,e in enumerate(row['windows']):
            if e['side'][0].upper()!=s:continue
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));mode=response(k,e)
            target=target_for(geo,e,z);entry=next(q for q in c['events'] if q['index']==j);g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr].copy()
            # Before contact, approach the final grip from the exterior rather than
            # cutting diagonally through a closed door, lid, cardboard box or drawer.
            pre=[u for u,h in gate['events'][j]['penetration'] if u<a]
            if pre and a>3:
                lo=max(0,min(min(pre)-18,a-32));prev=[q.get('end_exclusive',q.get('end')) for q in row['windows'] if q['side'][0].upper()==s and q.get('end_exclusive',q.get('end'))<=a]
                if prev:lo=max(lo,max(prev))
                if a-lo>=5:
                    test=np.unique(np.linspace(lo,a,min(14,a-lo+1)).astype(int));best=None;A=W[lo].copy();B=W[a].copy()
                    for kdir,dd in enumerate(dirs):
                        coeff=ease((test-lo)/(a-lo));arc=np.sin(np.pi*coeff)
                        goal=A[:3,3]+coeff[:,None]*(B[:3,3]-A[:3,3]);q=R.from_matrix(A[:3,:3].T@B[:3,:3]).as_rotvec()
                        ori=A[:3,:3]@R.from_rotvec(coeff[:,None]*q).as_matrix();cost=np.zeros(4);am=np.array([.025,.055,.095,.140])
                        for t,fr in enumerate(test[:-1]):
                            tree,M=target(int(fr));P=sk.points(g[fr]);P=(P-W[fr,:3,3]*1000)@W[fr,:3,:3]@ori[t].T+goal[t]*1000
                            offsets=arc[t]*am[:,None]*dd*1000;cost+=field_cost(tree,M,P,offsets,sk,'free')
                            corners=tables[k].get('corners')
                            if corners:
                                eq=ConvexHull(np.array(corners)[:,:2]).equations
                                for h,o in enumerate(offsets):
                                    V=(P+o)*.001;depth=np.minimum(-(V[:,:2]@eq[:,:2].T+eq[:,2]).max(1),np.median(np.array(corners)[:,2])-V[:,2]).max()*1000
                                    cost[h]+=50*max(0,depth-1)**2
                        cost+=am*20;i=int(cost.argmin())
                        if best is None or cost[i]<best[0]:best=float(cost[i]),dd*am[i]
                    ix=np.arange(lo,a+1);coeff=ease((ix-lo)/(a-lo));W[ix,:3,3]=A[:3,3]+coeff[:,None]*(B[:3,3]-A[:3,3])+np.sin(np.pi*coeff)[:,None]*best[1]
                    W[ix,:3,:3]=A[:3,:3]@R.from_rotvec(coeff[:,None]*q).as_matrix()
                    realize(x,g,s,W);recipe.append(dict(event=j,approach=[lo,a],arc_m=best[1].tolist()))
            trouble=np.array(getbad(entry),dtype=int)
            if 0<len(trouble)<=.9*(b-a):
                g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr].copy();shift=np.zeros((n,3))
                mask=np.zeros(n,bool);mask[trouble]=True
                for lo,hi in runs(maximum_filter1d(mask,3),grid):
                    lo=max(a,lo);hi=min(b-1,hi)
                    if lo>hi:continue
                    fs=np.unique(np.r_[lo,np.arange(lo,hi+1,2),hi]);path=[]
                    for fr in fs:
                        tree,M=target(int(fr));P=sk.points(g[fr]);off=np.concatenate([dirs[:1],*(dirs[1:]*d for d in (.4,1.,2.2,4.5,8.))])
                        costs=field_cost(tree,M,P,off,sk,mode)+.08*(off*off).sum(1)
                        path.append(off[costs.argmin()])
                    lo1=max(0,lo-3);hi1=min(n-1,hi+3);labs=list(fs);vals=path
                    if lo1<lo:labs.insert(0,lo1);vals.insert(0,np.zeros(3))
                    if hi1>hi:labs.append(hi1);vals.append(np.zeros(3))
                    ix=np.arange(lo1,hi1+1);shift[ix]=PchipInterpolator(labs,vals,axis=0)(ix)
                W[:,:3,3]+=shift*.001;realize(x,g,s,W)
        # Native axial redistribution about the elbow-to-wrist segment does not
        # displace the wrist or change its world rotation, even at peak tilt.
        g=fk(x,prior['parents'],z['world_transform']);el=names.index(s+'_Forearm');sh=names.index(s+'_Upperarm')
        ax=unit(g[:,wr,:3,3]-g[:,el,:3,3]);old=g[:,el,:3,:3];hn=g[:,wr,:3,:3];up=g[:,sh,:3,:3]
        best=np.full(n,np.inf);angles=np.zeros(n)
        for deg in [0,*[v for d in range(2,95,2) for v in (d,-d)]]:
            ff=R.from_rotvec(ax*np.deg2rad(deg)).as_matrix()@old;er=up.transpose(0,2,1)@ff;hr=ff.transpose(0,2,1)@hn
            e1=np.rad2deg(R.from_matrix(prior['rest'][el,:3,:3].T@er).magnitude())
            e2=np.rad2deg(R.from_matrix(prior['rest'][wr,:3,:3].T@hr).magnitude());cost=np.maximum(0,e1-limits(names[el])[0]+1)**2+np.maximum(0,e2-limits(names[wr])[0]+1)**2+deg*deg*.00015
            change=cost<best;angles[change]=deg;best=np.minimum(cost,best)
        ff=R.from_rotvec(ax*np.deg2rad(gaussian_filter1d(angles,1.2))[:,None]).as_matrix()@old
        x[:,el,:3,:3]=up.transpose(0,2,1)@ff;x[:,wr,:3,:3]=ff.transpose(0,2,1)@hn
    out=folder/'trajectory'/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    cfg.update(trajectory_recipe=recipe,trajectory_parent=v,trajectory_code_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'))
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print(k,flush=True)
def safe(k):
    try:repair(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:list(pool.map(safe,args or [k for k in specs if not k.startswith('pour_')]))
