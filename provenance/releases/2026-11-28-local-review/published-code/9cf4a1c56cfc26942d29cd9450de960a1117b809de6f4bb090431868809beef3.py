"""Fit real pad vertices, whole-hand clearance and native finger angles on contact keyframes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from material_grasp import *
def influences(sk,joints):
    out=[]
    for joint in joints:
        descendants=[]
        for i,b in enumerate(sk.bones):
            while b>=0:
                if b==joint:descendants.append(i);break
                b=parents[b]
        out.append(sk.coeff[:,descendants,3].sum(1))
    return np.stack(out,1)
def do_event(row,z,ev,field,stop):
    side=ev['side'][0].upper();a,b=ev['start'],ev['end_exclusive'];frames=np.unique(np.r_[np.arange(a,b,3),b-1]);sk=skins[side];ds=ev.get('digits') or [0,1,2];n=len(frames);rr=np.arange(n)[:,None]
    W=z['world_transform'];start=z['local'][frames];x=start.copy();u,h,w=jids(side);fids=finger_bones(side)
    # Active finger axes in the bone frame. Long fingers flex in their native signed z plane.
    joints=np.r_[np.repeat(fids[0],3),fids[1:].ravel()]
    axes=np.r_[np.tile(np.eye(3),(3,1)),np.tile([0,0,1 if side=='R' else -1],(12,1))]
    skinW=influences(sk,joints);tip=sk.tip;delta=np.zeros((n,3));Q=np.tile(np.eye(3),(n,1,1));fdelta=np.zeros((n,len(joints)));root=int(np.flatnonzero(parents<0)[0]);Gs=fk(start,parents,W);C=Gs[:,parents[u],:3,:3]
    upper0=Gs[:,u,:3,:3];source_flex=angles(start,rest,names,side);cap=np.stack((angular['MCP_max'],[85]*4,[65]*4),1)
    for it in range(28):
        g=fk(x,parents,W);points=whole_skin(g,sk);dot=lambda a,b:(a*b).sum(-1)
        if isinstance(field,Field):
            d=field.query(points,frames);cid=np.stack([v[np.argmin(abs(d[:,v]),axis=1)] for v in tip],1);dc=abs(d[rr,cid]);unused=[v for v in range(5) if v not in ds];dc[:,unused]=1e4
            # Use the thumb and the nearest permitted opposing finger for a grasp.
            if 0 in ds and len(ds)>1:
                opposing=dc[:,1:].argmin(1)+1;cid=np.c_[cid[:,0],cid[np.arange(n),opposing]]
            else:cid=np.take_along_axis(cid,np.argsort(dc,axis=1)[:,:min(2,len(ds))],axis=1)
            pid=np.argpartition(d,5,axis=1)[:,:5];vtx=np.c_[pid,cid];pos=points[rr,vtx]
            sd=d[rr,vtx];normal=np.stack([(field.query(pos+.0007*ax,frames)-field.query(pos-.0007*ax,frames))/.0014 for ax in np.eye(3)],2)
            err=np.c_[np.minimum(0,sd[:,:5]+.0014),sd[:,5:]-.00055];wt=np.c_[np.where(err[:,:5]<0,2.6,0),np.full(cid.shape,1.5)]
        else:
            mat=field[frames];chosen=[];destinations=[]
            for di in ds:
                idx=tip[di][::2];sq=((points[:,idx,None]-mat[:,None])**2).sum(-1);t=sq.reshape(n,-1).argmin(1)
                chosen.append(idx[t//len(mat[0])]);destinations.append(mat[np.arange(n),t%len(mat[0])])
            cid=np.stack(chosen,1);target=np.stack(destinations,1);vtx=np.repeat(cid,3,axis=1);pos=points[rr,vtx]
            normal=np.tile(np.eye(3),(n,len(ds),1));err=dot(pos-np.repeat(target,3,axis=1),normal);wt=np.ones(err.shape)
        # Analytic point Jacobian for each active digit follows the actual skinning weights.
        cross0=np.cross(pos-g[:,None,u,:3,3],normal);bone=g[:,joints];ax=mv(bone[:,:,:3,:3],axes);local=np.cross(pos[:,:,None]-bone[:,None,:,:3,3],normal[:,:,None])
        finger=(local*ax[:,None]).sum(-1)*skinW[vtx];jac=np.concatenate([normal,cross0,finger],2)*wt[:,:,None]
        reg=np.array([.025]*3+[.0018]*3+[.000065]*21);H=tr(jac)@jac+np.diag(reg)
        damp=np.c_[delta*.006,matrot(Q)*.0003,fdelta*.000008]
        dx=np.linalg.solve(H,-tr(jac)@(err*wt)[:,:,None]-damp[:,:,None])[:,:,0];dx=smooth(dx,.64,axis=0,mode='nearest') if n>1 else dx
        delta=clipped(delta+clipped(dx[:,:3],.008),.085);Q=mats(clipped(matrot(mats(clipped(dx[:,3:6],.045))@Q),.47));fdelta=np.clip(fdelta+np.clip(dx[:,6:],-.085,.085),-.86,.86)
        x[:,root,:3,3]=start[:,root,:3,3]+delta@W[:3,:3];x[:,u,:3,:3]=tr(C)@Q@upper0
        th=fids[0];pose=start[:,th,:3,:3]@mats(fdelta[:,:9].reshape(n,3,3));x[:,th,:3,:3]=rest[th,:3,:3]@mats(clipped(matrot(tr(rest[th,:3,:3])@pose),np.deg2rad([68,55,65])[None,:,None]))
        spread=np.clip(source_flex+deg(fdelta[:,9:].reshape(n,4,3)),0,cap)-source_flex
        x[:,fids[1:],:3,:3]=start[:,fids[1:],:3,:3]@mats(np.deg2rad(spread[:,:,:,None])*axes[-1])
    ids=np.r_[u,fids.ravel()]
    return frames,delta,ids,matrot(tr(start[:,ids,:3,:3])@x[:,ids,:3,:3])
def phase(z,row,fs,base):
    n=len(z['local']);d=np.zeros((n,3));total=np.zeros(n);turn=np.zeros((n,len(names),3));cnt=np.zeros((n,len(names)))
    for j,e in enumerate(row['events']):
        a,b=e['start'],e['end_exclusive'];ii=np.arange(a,b);ref=next(x for x in base if x['event']==j)
        span=np.arange(max(0,a-19),min(n,b+19));alpha=ease((span-a+19)/19)*ease((b+18-span)/19)
        if gate([ref]):total[span]+=alpha;continue
        frames,delta,ids,rot=do_event(row,z,e,fs[j],b)
        def inter(v):
            v=v.reshape(len(frames),-1);return np.stack([np.interp(span,frames,v[:,l]) for l in range(v.shape[1])],1)
        d[span]+=inter(delta)*alpha[:,None];total[span]+=alpha
        turn[span[:,None],ids]+=inter(rot).reshape(len(span),len(ids),3)*alpha[:,None,None];cnt[span[:,None],ids]+=alpha[:,None]
    delta=d/np.maximum(1,total)[:,None];turn/=np.maximum(1,cnt)[:,:,None];return delta,turn
def solve_task(k):
    p=dest/k;o=OUTPUT/k;base_path=o if (o/'analysis.json').exists() else p
    row=read(p/'task.json');fs=sources(row);c=read(base_path/'analysis.json');base=c['contacts']
    if gate(base):return k,'skip'
    z=dict(np.load(base_path/'worker.npz'));src=np.load(p/'source.npz');old=fk(src['local'],parents,src['world_transform']);d,turn=phase(z,row,fs,base)
    W=z['world_transform'];r=int(np.flatnonzero(parents<0)[0]);ids=np.flatnonzero(np.max(abs(turn),axis=(0,2))>1e-8)
    for sigma,factor in [(1.5,1),(3,1),(5,1),(5,.82),(6,.60),(7,.40),(8,.22)]:
        y=z['local'].copy();y[:,r,:3,3]+=smooth(d,sigma,axis=0,mode='nearest')@W[:3,:3]*factor
        y[:,ids,:3,:3]=y[:,ids,:3,:3]@mats(smooth(turn[:,ids],sigma,axis=0,mode='nearest')*factor)
        g=fk(y,parents,W);mm=motion(g,y);after={}
        for s in 'LR':
            m,bad=limits(y,g,s);rates={names[j]:round(peakrot(y[:,j,:3,:3]),3) for j in [*jids(s),*finger_bones(s).ravel()]}
            if bad.any() or m['肘横移']['max']>8 or max(rates.values())>6 or rates[s+'_Hand']>4 or mm[s]['wrist_speed_peak_mm_frame']>42 or mm[s]['wrist_accel_peak_mm_frame2']>14 or hits_all(g,skins[s]).any():break
            after[s]=dict(joints=m,bad=0,cross=0,peak_steps=rates,**mm[s])
        else:
            if paired(g).any():continue
            ev=contacts(row,g,old,fs)
            if not gate(ev) and (loss(ev)>loss(base)*.88 or any(gate([b]) and not gate([e]) for b,e in zip(base,ev))):continue
            o.mkdir(exist_ok=True,parents=True);np.savez_compressed(o/'worker.npz',**dict(z,local=y));sha=hashlib.sha256((o/'worker.npz').read_bytes()).hexdigest()
            (o/'analysis.json').write_text(json.dumps(dict(c,worker_sha256=sha,after=after,contacts=ev,pad_surface_fit=True),ensure_ascii=False));(o/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=[])))
            return k,'pass' if gate(ev) else 'gain',round(loss(base),1),round(loss(ev),1)
    return k,'retain'
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        from concurrent.futures import as_completed
        for f in as_completed([pool.submit(solve_task,k) for k in sys.argv[1:] or [r['key'] for r in read(dest/'index.json')]]):
            try:print(f.result(),flush=True)
            except Exception:traceback.print_exc()
