"""Register a native grasp to a moving surface and preserve the hand-to-object transform through the load phase."""
from sequence_contact import *
from scipy.spatial.transform import Rotation
def hinge_template(field,sk,frames,G,digits):
    count=len(frames);sel=np.unique(np.r_[np.arange(0,len(sk.coef),3),*[idx[::2] for idx in sk.tip]])
    sites=sk.coef[sel]@G[:,sk.bones,:3,:].transpose(0,1,3,2).reshape(count,-1,3)
    ids=[np.flatnonzero(np.isin(sel,sk.tip[d])) for d in digits];center=sites[:,np.concatenate(ids)].mean(1);q=np.tile(np.eye(3),(count,1,1));delta=np.zeros((count,3));best=np.full(count,np.inf);bestq=q.copy();bestd=delta.copy();row=np.arange(count)[:,None]
    for it in range(38):
        points=(sites-center[:,None])@tr(q)+center[:,None]+delta[:,None]
        sd=field.query(points,frames);touch=np.stack([v[abs(sd[:,v]).argmin(1)] for v in ids],1)
        near=np.argpartition(sd,6,axis=1)[:,:6];indices=np.c_[near,touch];pp=points[row,indices];dd=sd[row,indices];t=dd[:,6:]
        pen=np.maximum(0,-sd.min(1)-.0009);miss=np.sort(abs(t),axis=1)[:,min(1,len(ids)-1)]
        score=2.8*pen+2*miss+.22*np.mean(abs(t),axis=1)+.025*np.linalg.norm(delta,axis=1)
        ok=score<best;best[ok]=score[ok];bestq[ok]=q[ok];bestd[ok]=delta[ok]
        normal=np.stack([(field.query(pp+h*.00065,frames)-field.query(pp-h*.00065,frames))/.0013 for h in np.eye(3)],2)
        jac=np.concatenate([normal,np.cross(pp-(center+delta)[:,None],normal)],2)
        wt=np.c_[np.where(dd[:,:6]<-.00065,2.7,0),np.ones(t.shape)*1.35];err=np.c_[np.minimum(0,dd[:,:6]+.00065),t-.0004]
        J=jac*wt[:,:,None];H=tr(J)@J+np.diag([.018]*3+[.00006]*3)
        damp=np.c_[delta*.012,matrot(q)*.00002]
        dz=np.linalg.solve(H,(-tr(J)@(wt*err)[:,:,None])-damp[:,:,None])[:,:,0]
        delta=clipped(delta+clipped(dz[:,:3],.006),.06)
        q=mats(clipped(matrot(mats(clipped(dz[:,3:],.092))@q),.72))
    return best,bestq,bestd,center
def adapt(z,row,old,fs,base,variant,template=None,ramp=22,limit=.23):
    x=z['local'].copy();world=z['world_transform'];G=fk(x,parents,world);n=len(x);t=np.arange(n);weights=np.zeros((n,2));offset=np.zeros((n,2,3));root=int(np.flatnonzero(parents<0)[0]);goals=[];shape=z if template is None else template;TG=G if template is None else fk(shape['local'],parents,world)
    for j,e in enumerate(row['events']):
        a,b=e['start'],e['end_exclusive'];s=e['side'][0].upper();si='LR'.index(s);sk=skins[s];field=fs[j];ds=e.get('digits') or [0,1,2];ii=np.arange(a,b);u,h,w=jids(s);fingers0=finger_bones(s).ravel()
        if not isinstance(field,Field):continue
        if gate([next(ev for ev in base if ev['event']==j)]):continue
        # Rank several native postures from this phase, including the most nearly opposed contact.
        indexes=np.unique(np.linspace(a,b-1,min(31,b-a),dtype=int));bests,rot,shift,cen=hinge_template(field,sk,indexes,TG[indexes],ds)
        skel_gain=np.linalg.norm(pads(TG[indexes],s)[:,ds].mean(1)-pads(old[indexes],s)[:,ds].mean(1),axis=-1)
        choices=np.argsort(bests+np.minimum(skel_gain,.1)*.025);ix=choices[min(variant,len(choices)-1)];ref=indexes[ix]
        F=field.T[ii];dR=F[:,:3,:3]@field.T[ref,:3,:3].T
        wrist=TG[ref,w,:3,3];template=(wrist-cen[ix])@rot[ix].T+cen[ix]+shift[ix]
        goal=mv(dR,template-field.T[ref,:3,3])+F[:,:3,3];wantU=rot[ix]@TG[ref,u,:3,:3]
        desired=dR@wantU;rotU=tr(G[ii,parents[u],:3,:3])@desired
        span=np.arange(max(0,a-ramp),min(n,b+ramp));ids=np.clip(span-a,0,len(ii)-1);alpha=ease((span-a+ramp)/ramp)*ease((b+ramp-1-span)/ramp)
        x[span,u,:3,:3]=qslerp(x[span,u,:3,:3],rotU[ids],alpha[:,None])
        for joint in [h,w,*fingers0]:x[span,joint,:3,:3]=qslerp(x[span,joint,:3,:3],np.broadcast_to(shape['local'][ref,joint,:3,:3],(len(span),3,3)),alpha[:,None])
        goals.append((span,ii,ids,si,s,goal,alpha))
    gg=fk(x,parents,world)
    for span,ii,ids,si,s,goal,alpha in goals:
        w=jids(s)[2];d=goal-gg[ii,w,:3,3];offset[span,si]+=d[ids]*alpha[:,None];weights[span,si]+=alpha
    # Retain the source support of the other loaded arm. No unlabelled pose change is allowed during its hold.
    for s in 'LR':
        si='LR'.index(s)
        for j,e in active_events(row,s):
            a,b=e['start'],e['end_exclusive'];weights[a:b,si]=np.maximum(1,weights[a:b,si])
    shift=offset.sum(1)/np.maximum(1,weights.sum(1))[:,None];shift=clipped(shift,limit)
    for sig in (1.,2.2,4.,7.,10.):
        y=x.copy();y[:,root,:3,3]+=smooth(shift,sig,axis=0,mode='nearest')@world[:3,:3]
        for s in 'LR':
            u,h,w=jids(s);js=[u,h,w,*finger_bones(s).ravel()]
            for j in js:
                if sig>1 or peakrot(y[:,j,:3,:3])>4:y[:,j,:3,:3]=signsafe(y[:,j,:3,:3],sig)
        g=fk(y,parents,world);metrics=motion(g,y);after={}
        for s in 'LR':
            m,bad=limits(y,g,s);js=[*jids(s),*finger_bones(s).ravel()];rates={names[j]:round(peakrot(y[:,j,:3,:3]),3) for j in js}
            if bad.any() or m['肘横移']['max']>8 or max(rates.values())>6 or rates[s+'_Hand']>4 or metrics[s]['wrist_speed_peak_mm_frame']>42 or metrics[s]['wrist_accel_peak_mm_frame2']>14:break
            after[s]=dict(joints=m,bad=0,peak_steps=rates,**metrics[s])
        else:
            yield y,g,after
def check_task(k):
    p=dest/k;o=OUTPUT/k;base_path=o if (o/'analysis.json').exists() else p
    row=read(p/'task.json');fs=sources(row);c=read(base_path/'analysis.json');base=c['contacts']
    if gate(base) or not any(isinstance(f,Field) for f in fs.values()):return k,'skip'
    z=dict(np.load(base_path/'worker.npz'));src=np.load(p/'source.npz');old=fk(src['local'],parents,src['world_transform']);best=loss(base);store=None
    template=dict(np.load(p/'first-solution.npz'))
    for var,ramp,seed in [(0,52,template),(1,38,template),(5,65,template),(0,55,None),(3,70,None)]:
        for y,g,a in adapt(z,row,old,fs,base,var,seed,ramp,.39):
            ev=contacts(row,g,old,fs);v=loss(ev)
            if v>=best or (not gate(ev) and v>loss(base)*.87) or any(gate([b]) and not gate([e]) for b,e in zip(base,ev)):continue
            if paired(g).any() or any(hits_all(g,skins[s]).any() for s in 'LR'):continue
            best=v;store=y,ev,a
            if gate(ev):break
        if store and gate(store[1]):break
    if store:
        x,ev,m=store
        for s in 'LR':m[s]['cross']=0
        o.mkdir(exist_ok=True,parents=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x));sha=hashlib.sha256((o/'worker.npz').read_bytes()).hexdigest()
        (o/'analysis.json').write_text(json.dumps(dict(c,worker_sha256=sha,after=m,contacts=ev,material_grasp=True),ensure_ascii=False));(o/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=[])))
        return k,'pass' if gate(ev) else 'gain',round(loss(base),1),round(best,1)
    return k,'retain'
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        from concurrent.futures import as_completed
        for f in as_completed([pool.submit(check_task,k) for k in sys.argv[1:] or [r['key'] for r in read(dest/'index.json')]]):
            try:print(f.result(),flush=True)
            except Exception:traceback.print_exc()
