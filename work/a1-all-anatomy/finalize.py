"""Resolve angular branch changes and fit a continuous body shift to both hand contact patches."""
from refine import *
from scipy.ndimage import median_filter
def peakrot(mat):return float(deg(np.linalg.norm(matrot(tr(mat[1:])@mat[:-1]),axis=-1)).max())
def stabilize(x,world):
    orig=x.copy();g=fk(x,parents,world);n=len(g)
    for s in 'LR':
        ids=jids(s);u,e,w=ids;bits=hits_all(g,skins[s]);assert not bits.any()
        S=g[:,u,:3,3];C=g[:,parents[u],:3,:3];sp=g[:,names.index('Spine02'),:3,3];lateral=unit(g[:,jids('R')[0],:3,3]-g[:,jids('L')[0],:3,3])
        E=x[:,e,:3,:3];actual=neutral_forearm(g,ids,s);axis=unit(rest[w,:3,3]);neutral=E@axisrot(axis,-np.deg2rad(actual))
        neutralQ=R.from_matrix(neutral).as_quat();roll=actual
        for sig in [0,1.5,2.6,4.,6.,9.,13.,18.,25.,35.,55.]:
            q0=neutral if sig==0 else signsafe(neutral,sig)
            rr=roll if sig==0 else smooth(roll,sig,mode='nearest')
            ans=q0@axisrot(axis,np.deg2rad(rr))
            if peakrot(ans)<=6:break
        x[:,e,:3,:3]=ans
        U0=x[:,u,:3,:3].copy()
        for sigma in [0,1.5,2.6,4.,6.,9.,13.,18.,25.,35.,55.,90.,150.,250.]:
            newU=U0 if sigma==0 else signsafe(U0,sigma)
            el=S+mv(C@newU,rest[e,:3,3]);l=((el-sp)*lateral).sum(1)
            if peakrot(newU)<=6 and 1000*abs(np.diff(l)).max()<7.93:break
        x[:,u,:3,:3]=newU
        W=x[:,w,:3,:3];wrvals=relative_angles(tr(rest[w,:3,:3])@W)
        for width in [0,1.2,2.5,4.,7.,12.,20.,35.,60.]:
            val=wrvals if not width else smooth(wrvals,width,axis=0,mode='nearest')
            F,D,T=np.deg2rad(val).T;aim=np.stack([-np.sin(F)*np.cos(D),np.cos(F)*np.cos(D),np.sin(D)],1);ax=np.cross([0,1.,0],aim)
            out=rest[w,:3,:3]@axisrot(unit(ax),np.arctan2(np.linalg.norm(ax,axis=1),aim[:,1]))@axisrot([0.,1.,0.],T)
            if peakrot(out)<=4:break
        x[:,w,:3,:3]=out
        # Smooth finger DOFs only if needed; interpolation is checked on the skinned hand.
        js=finger_bones(s).ravel();steps=max(peakrot(x[:,j,:3,:3]) for j in js)
        if steps>6:
            before=x[:,js,:3,:3].copy()
            for width in (1.4,2.7,4.,7.,12.,20.,35.):
                for ij,j in enumerate(js):x[:,j,:3,:3]=signsafe(before[:,ij],width)
                if max(peakrot(x[:,j,:3,:3]) for j in js)<=5.9:break
            fingers(x,dict(world_transform=world),s,g)
    return x
def projected_shift(field,ii,points,tipsets,ds):
    # Optimize all penetrated skin samples and opposed digit pads in metres.
    sample=np.unique(np.r_[np.arange(0,points.shape[1],4),*[v[::2] for v in tipsets]])
    V=points[:,sample];idxs=[np.flatnonzero(np.isin(sample,tipsets[d])) for d in ds]
    n=len(ii);row=np.arange(n)[:,None];ofs=np.zeros((n,3));best=np.full(n,1e20);saved=ofs.copy()
    for _ in range(15):
        p=V+ofs[:,None];sd=field.query(p,ii)
        ip=np.argsort(sd,axis=1)[:,:12];idx=np.concatenate([v[np.argsort(abs(sd[:,v]),axis=1)[:,:3]] for v in idxs],1)
        ipall=np.c_[ip,idx];pv=p[row,ipall];dist=sd[row,ipall];pen=np.minimum(0,dist[:,:12]+.0007)
        weight=np.concatenate([np.where(pen<0,3.2,0),np.full((n,idx.shape[1]),1.15)],1)
        err=np.c_[pen,dist[:,12:]-.0002];obj=8*pen.min(1)**2+np.mean(err[:,12:]**2,axis=1)+.002*(ofs**2).sum(1)
        take=obj<best;saved[take]=ofs[take];best[take]=obj[take]
        norm=np.stack([(field.query(pv+h*.00075,ii)-field.query(pv-h*.00075,ii))/.0015 for h in np.eye(3)],2)
        J=norm*weight[:,:,None];JT=tr(J)
        dz=np.linalg.solve(JT@J+.15*np.eye(3),(-JT@(err*weight)[:,:,None]-.03*ofs[:,:,None]))[:,:,0]
        ofs+=clipped(dz,.012)
        ofs=clipped(smooth(ofs,.9,axis=0,mode='nearest'),.105)
    return smooth(median_filter(saved,size=(3,1)),1.7,axis=0,mode='nearest')
def make(k):
    p=dest/k;row=read(p/'task.json');normalize_events(row);c=read(p/'analysis.json');fs=sources(row);src=dict(np.load(p/'source.npz'));old=fk(src['local'],parents,src['world_transform']);z=dict(np.load(p/'worker.npz'));world=z['world_transform'];x=z['local'];n=len(x);ff=np.arange(n)
    b=p/'prior-finalize.npz'
    if not b.exists():shutil.copyfile(p/'worker.npz',b)
    else:z=dict(np.load(b));x=z['local']
    gg=fk(x,parents,world);before=contacts(row,gg,old,fs);steps=max(peakrot(x[:,j,:3,:3]) for s in 'LR' for j in [*jids(s),*finger_bones(s).ravel()])
    jitter=max(limits(x,gg,s)[0]['肘横移']['max'] for s in 'LR')
    bad_time=steps>6 or jitter>8 or max(peakrot(x[:,jids(s)[2],:3,:3]) for s in 'LR')>4
    if bad_time:x=stabilize(x.copy(),world)
    g=fk(x,parents,world);pre=contacts(row,g,old,fs)
    def score(ee):
        return sum(e.get('hand_depth_max_mm',0)*.8+max(0,.98-e.get('contact_fraction',0))*22+max(0,e.get('distance_p95_mm',0)-3)*.5 for e in ee)
    y=x.copy();ev=pre
    if score(pre)>3.2 or bad_time:
        shifts=[np.zeros((n,3)) for _ in 'LR'];weights=[np.zeros(n) for _ in 'LR']
        for j,e0 in enumerate(row['events']):
            s=e0['side'][0].upper();a,b0=e0['start'],e0['end_exclusive'];ii=np.arange(a,b0);field=fs.get(j);side='LR'.index(s);ds=e0.get('digits') or [0,1,2];sk=skins[s]
            offset=np.zeros((len(ii),3))
            if isinstance(field,Field):
                # Compute patches in short chunks with overlap, preserving the recorded surface motion.
                for start in range(0,len(ii),48):
                    lo=max(0,start-6);hi=min(start+54,len(ii));ix=ii[lo:hi];vv=whole_skin(g[ix],sk)
                    delta=projected_shift(field,ix,vv,sk.tip,ds)
                    stop=min(start+48,len(ii));offset[start:stop]=delta[start-lo:stop-lo]
            elif field is not None:
                pc=pads(g[ii],s)[:,ds].mean(1);patch=field[ii];near=np.linalg.norm(patch-pc[:,None],axis=-1).argmin(1);offset=patch[np.arange(len(ii)),near]-pc
            else:continue
            span=np.arange(max(0,a-18),min(n,b0+18));wt=ease((span-a+18)/16)*ease((b0+17-span)/16)
            shifts[side][span]+=offset[np.clip(span-a,0,len(ii)-1)]*wt[:,None];weights[side][span]+=wt
        common=clipped(smooth((shifts[0]+shifts[1])/np.maximum(1,weights[0]+weights[1])[:,None],2.2,axis=0,mode='nearest'),.11)
        root=int(np.flatnonzero(parents<0)[0]);y[:,root,:3,3]+=common@world[:3,:3];ev=contacts(row,fk(y,parents,world),old,fs)
        if score(ev)>=score(pre):y=x.copy();ev=pre
    final=fk(y,parents,world);checks={}
    for s in 'LR':
        q,bad=limits(y,final,s);cross=hits_all(final,skins[s]);checks[s]=dict(joints=q,bad=int(bad.sum()),cross=int((cross!=0).sum()),peak_steps={names[j]:round(peakrot(y[:,j,:3,:3]),2) for j in [*jids(s),*finger_bones(s).ravel()]})
    if any(t['bad'] or t['cross'] for t in checks.values()):
        raise ValueError([(s,t['bad'],t['cross']) for s,t in checks.items()])
    if np.array_equal(y,z['local']):shutil.copyfile(b,p/'worker.npz')
    else:np.savez_compressed(p/'worker.npz',**dict(z,local=y))
    c.update(contacts=ev,after=checks,worker_sha256=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest(),temporal_solve=bad_time)
    (p/'analysis.json').write_text(json.dumps(c,ensure_ascii=False));return k
def safe(k):
    try:return make(k)
    except Exception:(dest/k/'end.error').write_text(traceback.format_exc());return 'FAILED '+k
if __name__=='__main__':
    keys=sys.argv[1:] or [r['key'] for r in read(dest/'index.json')]
    with ProcessPoolExecutor(int(os.environ.get('A1_CPUS','5'))) as pool:
        for k in pool.map(safe,keys):print(k,flush=True)
