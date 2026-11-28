"""Move the shoulder and stance around a fixed loaded wrist to clear the native jacket."""
from view_audit import *
from sequence_contact import gate,loss,motion,paired,peakrot,signsafe
from scipy.ndimage import maximum_filter1d
from scipy.optimize import differential_evolution
folder=dest/'torso-candidates'
def clearance(pos,sp):
    y=(pos-sp[:,None,:3,3])@sp[:,:3,:3]@shape['chest'].T
    u=np.clip((y[:,:,2]-levels[0])/(levels[1]-levels[0]),0,len(levels)-1.000001);j=u.astype(int);f=(u-j)[:,:,None];sup=shape['support'][j]*(1-f)+shape['support'][j+1]*f
    return np.maximum.reduce(((y[:,:,:2]@normals.T-sup).max(2),levels[0]-y[:,:,2],y[:,:,2]-levels[-1])).min(1)
def cloud(g,s,stride):
    mats=[meshes[s+p][::stride] for p in ('hand','forearm')]
    flat=g[:,:,:3,:].transpose(0,1,3,2).reshape(len(g),-1,3)
    return np.concatenate([np.stack([m@f for f in flat]) for m in mats],axis=1)
def backs(g,x,s,dr,db):
    u,e,w=jids(s);E=x[:,e,:3,:3];R_e=g[:,e,:3,:3];base=rest[e,:3,:3];D=unit(rest[w,:3,3]);roll=neutral_forearm(g,(u,e,w),s)
    bend=deg(np.arccos(np.clip((unit(g[:,e,:3,3]-g[:,u,:3,3])*unit(g[:,w,:3,3]-g[:,e,:3,3])).sum(1),-1,1)))
    angle=np.clip(bend+db,30.25,129.75)-bend;rolladd=np.clip(roll+dr,-49.75,49.75)-roll
    # Rotate upper arm about elbow while keeping the forearm and wrist world poses locked.
    target=base@axisrot([1,0,0],np.deg2rad(angle))@base.T@E@axisrot(D,np.deg2rad(rolladd))
    U=R_e@tr(target);S=g[:,e,:3,3]-mv(U,rest[e,:3,3]);return target,U,S-g[:,u,:3,3]
def solve_one(k):
    p=dest/k;rr=read(p/'view-audit.json');baseline=max(v['peak'] for v in rr['torso'].values());o=folder/k
    if baseline<12:return k,'skip'
    row=read(p/'task.json');fs=sources(row);c=read(p/'analysis.json');z=dict(np.load(p/'worker.npz'));orig=np.load(p/'source.npz');old=fk(orig['local'],parents,orig['world_transform']);world=z['world_transform'];start=z['local'];y=start.copy();n=len(y);f=np.arange(n);root=int(np.flatnonzero(parents<0)[0]);spine=names.index('Spine02')
    for s in sorted('LR',key=lambda s:-max(rr['torso'][s+v]['peak'] for v in ('hand','forearm'))):
        if max(rr['torso'][s+v]['peak'] for v in ('hand','forearm'))<10:continue
        g=fk(y,parents,world);sp=g[:,spine];cloud0=cloud(g,s,18);bad=clearance(cloud0,sp);risk=np.clip((.012-bad)/.018,0,1)
        active_other=np.zeros(n);other='L' if s=='R' else 'R'
        for j,e in active_events(row,other):active_other=np.maximum(active_other,ease((f-e['start']+25)/25)*ease((e['end_exclusive']+24-f)/25))
        allowed=1-active_other
        concern=np.minimum(allowed,smooth(maximum_filter1d(risk,size=29),5.,mode='nearest'))
        if concern.max()<.1:continue
        ii=np.arange(0,n,8);ii=ii[concern[ii]>.01]
        if len(ii)==0:continue
        # Find a stable pair of forearm-roll and elbow-flexion corrections for the complete phase.
        G=g[ii];X=y[ii];C=cloud0[ii];Sp=sp[ii];blend=concern[ii]
        def cost(dr,db):
            E,U,d=backs(G,X,s,dr*blend,db*blend);dist=clearance(C-d[:,None],Sp);pen=np.maximum(0,.005-dist)*1000
            return (pen**2).mean()*.6+pen.max()**2*.4+1350*np.mean(np.linalg.norm(d,axis=1)**2)+.002*(dr*dr+db*db)
        cand=min([(cost(dr,db),dr,db) for dr in (-58,-33,0,33,58) for db in (-60,-32,0,32,60)],key=lambda t:t[0])
        best=cand
        for dr in np.arange(cand[1]-16,cand[1]+17,8):
            for db in np.arange(cand[2]-16,cand[2]+17,8):
                v=cost(dr,db)
                if v<best[0]:best=(v,dr,db)
        E,U,d=backs(g,y,s,best[1]*concern,best[2]*concern);u,e,w=jids(s)
        y[:,u,:3,:3]=tr(g[:,parents[u],:3,:3])@U;y[:,e,:3,:3]=E;y[:,root,:3,3]+=d@world[:3,:3]
    ids=[root,*[j for s in 'LR' for j in jids(s)[:2]]];G0=fk(start,parents,world);bounds0={s:clearance(cloud(G0,s,3),G0[:,spine]) for s in 'LR'}
    for sig,factor in [(1,1),(3,1),(5,.9),(8,.7),(12,.45)]:
        x=start.copy();turn=matrot(tr(start[:,ids,:3,:3])@y[:,ids,:3,:3]);x[:,ids,:3,:3]=x[:,ids,:3,:3]@mats(smooth(turn,sig,axis=0,mode='nearest')*factor)
        x[:,root,:3,3]+=smooth(y[:,root,:3,3]-x[:,root,:3,3],sig,axis=0,mode='nearest')*factor;g=fk(x,parents,world);mm=motion(g,x);out={}
        for s in 'LR':
            m,bad=limits(x,g,s);rates={names[j]:round(peakrot(x[:,j,:3,:3]),3) for j in [*jids(s),*finger_bones(s).ravel()]}
            if bad.any() or m['肘横移']['max']>8 or max(rates.values())>6 or mm[s]['wrist_speed_peak_mm_frame']>42 or mm[s]['wrist_accel_peak_mm_frame2']>14:break
            out[s]=dict(joints=m,bad=0,cross=0,peak_steps=rates,**mm[s])
        else:
            bounds={s:clearance(cloud(g,s,3),g[:,spine]) for s in 'LR'};mx0=max(-v.min() for v in bounds0.values())*1000;mx=max(-v.min() for v in bounds.values())*1000
            if mx>mx0-4:continue
            if any(max(0.,-bounds[s].min())>max(.004,-bounds0[s].min()+.002) for s in 'LR'):continue
            ev=contacts(row,g,old,fs);base=c['contacts']
            if any(gate([e0]) and not gate([e1]) for e0,e1 in zip(base,ev)) or loss(ev)>loss(base)+1.5:continue
            if paired(g).any() or any(hits_all(g,skins[s]).any() for s in 'LR'):continue
            o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x));sha=hashlib.sha256((o/'worker.npz').read_bytes()).hexdigest();(o/'analysis.json').write_text(json.dumps(dict(c,worker_sha256=sha,after=out,contacts=ev,torso_shoulder_fit=True),ensure_ascii=False));(o/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=[])))
            return k,mx0,mx
    return k,'retain'
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        from concurrent.futures import as_completed
        for ft in as_completed([pool.submit(solve_one,r['key']) for r in read(dest/'index.json')]):
            try:print(ft.result(),flush=True)
            except Exception:traceback.print_exc()
