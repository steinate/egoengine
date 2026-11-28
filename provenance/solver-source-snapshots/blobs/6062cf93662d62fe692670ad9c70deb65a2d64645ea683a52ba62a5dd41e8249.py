"""Fit both native arms and a common stance to material contact patches over time."""
from girdle import *
from bilateral import paired
from scipy.ndimage import minimum_filter1d
OUTPUT=dest/'candidates'
def gate(events):
    return all(e.get('contact_fraction',0)>=.9 and e.get('hand_depth_max_mm',0)<=4 for e in events)
def loss(events):
    return sum(max(0,1.-e.get('contact_fraction',0))*24+max(0,e.get('hand_depth_max_mm',0)-2)*1.65+max(0,e.get('distance_p95_mm',0)-2)*.48 for e in events)
def cached_event(row,g,old,fs):
    out=[]
    for j,e in enumerate(row['events']):
        f=fs[j];a,b=e['start'],e['end_exclusive'];frames=np.arange(a,b);s=e['side'][0].upper();sk=skins[s];ds=e.get('digits') or [0,1,2]
        ix=np.unique(np.r_[np.arange(0,len(sk.coef),5),*[v[::2] for v in sk.tip]])
        sets=[np.flatnonzero(np.isin(ix,sk.tip[d])) for d in ds]
        vertices=sk.coef[ix]@g[frames][:,sk.bones,:3,:].transpose(0,1,3,2).reshape(len(frames),-1,3)
        orig=sk.coef[ix]@old[frames][:,sk.bones,:3,:].transpose(0,1,3,2).reshape(len(frames),-1,3)
        shoulder=g[frames,jids(s)[0],:3,3]
        anchor=orig[:,np.concatenate(sets)].mean(1)
        if isinstance(f,Field):
            d=f.query(orig,frames);nearest=[idx[abs(d[:,idx]).argmin(1)] for idx in sets]
            anchor=orig[np.arange(len(frames))[:,None],np.stack(nearest,1)].mean(1)
        else:anchor=f[frames].mean(1)
        out.append((s,frames,f,vertices,sets,shoulder,anchor))
    return out
def fit(row,z,g,old,fs):
    n=len(g);Q=np.tile(np.eye(3),(n,2,1,1));delta=np.zeros((n,3))
    events=cached_event(row,g,old,fs);f_all=np.arange(n);root=int(np.flatnonzero(parents<0)[0]);W=z['world_transform']
    for it in range(24):
        H=np.broadcast_to(np.diag([.035]*3+[.013]*6),(n,9,9)).copy();rhs=np.zeros((n,9));weight=np.zeros(n)
        for s,ii,field,orig,sets,S,anchor in events:
            side='LR'.index(s);pos=(orig-S[:,None])@tr(Q[ii,side])+S[:,None]+delta[ii,None]
            jj=np.arange(len(ii))[:,None];center=S+delta[ii]
            def add(point,normal,error,importance):
                jac=np.zeros((*error.shape,9));jac[:,:,:3]=normal;jac[:,:,3+3*side:6+3*side]=np.cross(point-center[:,None],normal)
                mat=jac*importance[:,:,None];hm=tr(mat)@mat;rv=(-tr(mat)@(importance*error)[:,:,None])[:,:,0]
                first,last=ii[0],ii[-1];span=np.arange(max(0,first-20),min(n,last+21));blend=ease((span-first+20)/20)*ease((last+20-span)/20)
                curs=np.clip(span-first,0,len(ii)-1)
                H[span]+=hm[curs]*blend[:,None,None];rhs[span]+=rv[curs]*blend[:,None]
            if isinstance(field,Field):
                dist=field.query(pos,ii);selected=np.stack([ix[np.argmin(abs(dist[:,ix]),axis=1)] for ix in sets],1)
                inside=np.argsort(dist,axis=1)[:,:10];inds=np.c_[inside,selected];pv=pos[jj,inds];dd=dist[jj,inds];grad=np.stack([(field.query(pv+h*.0008,ii)-field.query(pv-h*.0008,ii))/.0016 for h in np.eye(3)],-1)
                weight1=np.c_[np.where(dd[:,:10]<-.0015,2.6,0),np.full(selected.shape,1.25)]
                err=np.c_[np.minimum(0,dd[:,:10]+.0015),dd[:,10:]-.0004]
                add(pv,grad,np.clip(err,-.10,.10),weight1)
                mean=pos[jj,selected].mean(1);wr=.48 if it<9 else .11
            else:
                points=field[ii];best=[];tar=[]
                for ix in sets:
                    d2=((pos[:,ix,None]-points[:,None])**2).sum(-1);idx=d2.reshape(len(ii),-1).argmin(1);best.append(pos[np.arange(len(ii)),ix[idx//len(points[0])]]);tar.append(points[np.arange(len(ii)),idx%len(points[0])])
                pv=np.stack(best,1);tg=np.stack(tar,1);mean=pv.mean(1)
                for axis in np.eye(3):add(pv,np.broadcast_to(axis,pv.shape),(pv-tg)@axis,np.ones(pv.shape[:2])*1.3)
                wr=.32
            pmean=mean[:,None]
            for axis in np.eye(3):add(pmean,np.broadcast_to(axis,pmean.shape),((mean-anchor)@axis)[:,None],np.full((len(ii),1),wr))
        dx=np.linalg.solve(H,rhs[:,:,None])[:,:,0];dx=smooth(dx,2.0,axis=0,mode='nearest')
        delta=clipped(delta+clipped(dx[:,:3],.019),.22)
        for side in (0,1):
            dr=clipped(dx[:,3+3*side:6+3*side],np.deg2rad(4.2))
            Q[:,side]=mats(dr)@Q[:,side]
    # Temporal projection is compared against the unaltered joint-legal trajectory.
    for sigma,factor in [(2,1.),(4,1.),(7,1.),(12,1.),(15,.83),(20,.65),(23,.43),(25,.23)]:
        x=z['local'].copy();x[:,root,:3,3]+=smooth(delta,sigma,axis=0,mode='nearest')@W[:3,:3]*factor
        for si,s in enumerate('LR'):
            u=jids(s)[0];rot=signsafe(Q[:,si],sigma);rot=mats(matrot(rot)*factor);x[:,u,:3,:3]=tr(g[:,parents[u],:3,:3])@rot@g[:,u,:3,:3]
        G=fk(x,parents,W);mm=motion(G,x);ok=True;after={}
        for s in 'LR':
            q,bad=limits(x,G,s);v=max(peakrot(x[:,j,:3,:3]) for j in jids(s))
            if bad.any() or q['肘横移']['max']>8 or v>6.01 or mm[s]['wrist_speed_peak_mm_frame']>42 or mm[s]['wrist_accel_peak_mm_frame2']>14:ok=False;break
            after[s]=dict(joints=q,bad=0,**mm[s])
        if ok:yield x,G,after
def run_one(key):
    p=dest/key;o=OUTPUT/key;o.mkdir(exist_ok=True,parents=True);row=read(p/'task.json');fs=sources(row);c=read(p/'analysis.json');base=c['contacts'];z=dict(np.load(p/'worker.npz'));orig=np.load(p/'source.npz')
    if gate(base):return key,'already passed'
    old=fk(orig['local'],parents,orig['world_transform']);g=fk(z['local'],parents,z['world_transform'])
    for x,G,m in fit(row,z,g,old,fs):
        ev=contacts(row,G,old,fs)
        if not gate(ev) and (loss(ev)>loss(base)*.84 or any(gate([b]) and not gate([e]) for b,e in zip(base,ev))):continue
        if paired(G).any():continue
        for s in 'LR':
            if hits_all(G,skins[s]).any():break
            m[s].update(cross=0,peak_steps={names[j]:round(peakrot(x[:,j,:3,:3]),2) for j in [*jids(s),*finger_bones(s).ravel()]})
        else:
            np.savez_compressed(o/'worker.npz',**dict(z,local=x));sha=hashlib.sha256((o/'worker.npz').read_bytes()).hexdigest()
            cc=dict(c,worker_sha256=sha,after=m,contacts=ev,sequence_contact_parent=c['worker_sha256'])
            (o/'analysis.json').write_text(json.dumps(cc,ensure_ascii=False));(o/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=[])))
            return key,'pass' if gate(ev) else 'gain',round(loss(base),1),round(loss(ev),1)
    return key,'no admissible gain'
if __name__=='__main__':
    jobs=sys.argv[1:] or [r['key'] for r in read(dest/'index.json')]
    with ProcessPoolExecutor(5) as pool:
        from concurrent.futures import as_completed
        for future in as_completed([pool.submit(run_one,k) for k in jobs]):
            try:print(future.result(),flush=True)
            except Exception:traceback.print_exc()
