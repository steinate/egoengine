"""Correct remaining wrist offsets at contact boundaries and resolve sampled grip losses."""
from polish import *
from scipy.optimize import minimize
from scipy.interpolate import PchipInterpolator
from itertools import product
def getbad(e):return e['missing_patch' if e['action']=='push' else 'missing_opposition']
def finalfit(k):
    if any(not check(k,v) for v in ('before','locked','after','refined','polished')):return
    row=specs[k];v=min(('locked','refined','polished','after'),key=lambda v:score(k,v));version=v; base=folder/('candidate' if v=='after' else v)/k
    z=dict(np.load(base/'worker.npz'));x=z['local'].copy();cfg=read(base/'config.json');n=len(x);grid=np.arange(n)
    gate=read(folder/'gates'/v/(k+'.json'));audit=read(folder/v/(k+'.json'));geo=Geometry(run,dict(row['input'],key=k));rec=[]
    for s,sk in skins.items():
        wr=names.index(s+'_Hand');idx=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        # Correct total native angles before re-establishing material contact.
        for j in idx:
            local=prior['rest'][j,:3,:3].T@x[:,j,:3,:3];rv=R.from_matrix(local).as_rotvec()
            lim=np.deg2rad(limits(names[j])[0]-.4);rn=np.linalg.norm(rv,axis=1)
            x[:,j,:3,:3]=prior['rest'][j,:3,:3]@R.from_rotvec(rv*np.minimum(1,lim/np.maximum(1e-8,rn))[:,None]).as_matrix()
        corners=tables[k].get('corners');eq=ConvexHull(np.array(corners)[:,:2]).equations if corners else None
        g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr].copy()
        shift=np.zeros((n,3));samples={}
        def table(P):
            if eq is None:return 0
            d=np.min(np.c_[-(P[:,:2]*.001@eq[:,:2].T+eq[:,2]).max(-1)*1000,np.median(np.array(corners)[:,2])*1000-P[:,2]],axis=1)
            return max(0,d.max())
        for j,e in enumerate(row['windows']):
            if e['side'][0].upper()!=s:continue
            mode=response(k,e);a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
            target=target_for(geo,e,z);ev=next(q for q in audit['events'] if q['index']==j)
            trouble=set(getbad(ev))
            for u,h in gate['events'][j]['penetration']:trouble.update(range(u,h+1))
            for u,h in gate['table'].get(s,[]):trouble.update(range(max(a-22,u),min(b,h+1)))
            if not trouble:continue
            flags=np.array([f in trouble for f in grid]);flags=maximum_filter1d(flags,5)
            for lo,hi in runs(flags,grid):
                lo=max(lo,a-20);hi=min(hi,b-1)
                if lo>hi:continue
                ix=np.unique(np.r_[lo,np.arange(lo,hi+1,8),hi])
                result=[]
                for f in ix:
                    tree,M=target(int(f));P=sk.points(g[f]);u=P*.001@M[:3,:3].T+M[:3,3]
                    ids=np.unique(np.r_[np.arange(0,len(P),5),np.concatenate([t[::2] for t in sk.tip])])
                    pp=u[ids];pads=[np.flatnonzero(np.isin(ids,t)) for t in sk.tip]
                    candidates=np.array(list(product((-1,0,1),repeat=3)),float)
                    # Search a hierarchy of small wrist translations in object coordinates.
                    # Every sample is tested against the actual triangles, including
                    # opposite face normals; no grip is inferred from pad distance alone.
                    best=np.zeros(3);bestval=np.inf
                    for scale in (5.,2.,.8):
                        off=best[None]+candidates*scale
                        v=pp[None]+off[:,None]*.001
                        q=tree.compute_closest_points(tensor(v.reshape(-1,3)),nthreads=1)
                        pts=q['points'].numpy().reshape(v.shape);nr=q['primitive_normals'].numpy().reshape(v.shape)
                        d=np.linalg.norm(v-pts,axis=2)*1000;sgn=np.sign(((v-pts)*nr).sum(2));normal=nr*sgn[:,:,None]
                        if mode=='cloth pinch':inside=np.zeros(len(v))
                        else:
                            sd=tree.compute_signed_distance(tensor(v.reshape(-1,3)),nthreads=1,nsamples=3).numpy().reshape(d.shape)
                            inside=np.maximum(0,-sd.min(1)*1000-.6)
                        cost=3.0*inside**2+.016*(off**2).sum(1)
                        for i in range(len(off)):
                            delta=off[i]@M[:3,:3];cost[i]+=4*max(0,table(P[ids]+delta)-1)**2
                            if f<a:continue
                            jj=[p[np.argsort(abs(d[i,p]-1))[:min(5,len(p))]] for p in pads]
                            gap=np.array([np.mean(d[i,t]) for t in jj])
                            if mode=='push':cost[i]+=min(gap)**2;continue
                            N=np.array([unit(normal[i,vv].mean(0)) for vv in jj]);crit=gap[0]**2+gap[1:]**2+70*np.maximum(0,N[1:]@N[0]+.45)**2
                            cost[i]+=np.min(crit)
                        i=cost.argmin()
                        if cost[i]<=bestval:best=off[i];bestval=float(cost[i])
                    result.append(best@M[:3,:3])
                f1=max(0,lo-8);f2=min(n-1,hi+8);labs=list(ix);vals=list(result)
                if f1<lo:labs.insert(0,f1);vals.insert(0,np.zeros(3))
                if f2>hi:labs.append(f2);vals.append(np.zeros(3))
                vv=np.arange(f1,f2+1);shift[vv]=PchipInterpolator(labs,vals,axis=0)(vv) if len(labs)>1 else vals[0]
            rec.append(dict(index=j,adjusted=len(trouble)))
        W[:,:3,3]+=smooth_offset(shift,.65)*.001;realize(x,g,s,W)
        # A table conflict during free approach is corrected after the target
        # adjustment, retaining the wrist at established contact.
        hold=np.zeros(n,bool)
        for e in row['windows']:
            if e['side'][0].upper()==s:hold[e.get('start',e.get('begin')):e.get('end_exclusive',e.get('end'))]=1
        if eq is not None:
            g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr].copy()
            h=np.array([table(sk.points(G))+.8 if not held else 0 for G,held in zip(g,hold)])*.001
            h=smooth_offset(maximum_filter1d(h,5),1.5);h[hold]=0;W[:,2,3]+=h.clip(0,.12);realize(x,g,s,W)
    out=folder/'finalfit'/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    cfg.update(contact_polish=rec,contact_parent=version,contact_code_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'))
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print(k,flush=True)
def safe_final(k):
    try:finalfit(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:list(pool.map(safe_final,args or [k for k in specs if not k.startswith('pour_')]))
