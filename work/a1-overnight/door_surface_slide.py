"""Move a working native grip along a door, checking fingers on both sides and the stationary chassis."""
from qualification import *
from appliance import shell,audit
from appliance_witness import check as witnesses
from lock import realize,ease,fingers,R
from material_grasp import material
from scipy.stats import qmc
V='overnight_door_surface_slide'
def solve(k,hinge_near=False):
    variant='overnight_rim_leverage' if hinge_near else V
    if plan[k]['freeze'] or plan[k]['variant']=='outward_push':return
    row=specs[k];events=row['windows']
    if len(events)!=1:return
    candidates=[]
    for f in (HERE/'scores').glob('*/'+k+'.json'):
        q=read(f);flags=[g for g in q['geometry_reasons'] if g not in ('穿过目标表面','对向抓握不足','指垫接触不足','手或前臂进入躯干')]
        if flags or 'matched' in q['variant'] or q['variant'] in (variant,V):continue
        candidates.append((q['miss']+max(q['world_accel_p99'].values())+1.5*sum(len(e['penetration']) for e in (q.get('gate') or {}).get('events',[])),q['variant']))
    if not candidates:return
    _,parent=min(candidates)
    if hinge_near and worker_path(k,V).exists():parent=V;e=events[0];s=e['side'][0].upper();a=e['start'];b=e['end_exclusive'];sk=skins[s];src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);n=len(x);fr=np.arange(n);w=names.index(s+'_Hand');js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
    geo=Geometry(run,dict(row['input'],key=k));tar=target_for(geo,e,z);T=material(geo,e,z);shelltree,B=shell(k);W=g[:,w];mid=(a+b)//2;tree,M=tar(mid)
    ids=np.unique(np.r_[np.arange(len(sk.coef))[::9],np.concatenate([d[::3] for d in sk.tip])]);tips=[np.flatnonzero(np.isin(ids,ii)) for ii in sk.tip];mode=response(k,e);window=np.unique(np.linspace(a,b-1,9,dtype=int));H=T@np.linalg.inv(T[mid]);rng=qmc.Sobol(5,scramble=True,seed=170).random_base2(10)*2-1
    allchoices=[];body_limit=4.
    for seed in np.unique(np.linspace(a,b-1,5,dtype=int)):
        P=sk.points(g[seed])*.001
        if crossings(P*1000,sk,g[seed],s):continue
        hm=np.linalg.inv(H[seed]);P=P@hm[:3,:3].T+hm[:3,3];ws=hm@W[seed];pts=P[ids];centers=np.stack([pts[t].mean(0) for t in tips]);pivot=(centers[0]+centers[1:4].mean(0))*.5 if mode!='push' else centers[1:4].mean(0)
        # Hinge direction defines the door tangent, even when selecting the horizontal rim.
        lin=(H[b-1]@np.linalg.inv(H[a]))[:3,:3];rv=R.from_matrix(lin).as_rotvec();vertical=unit(rv) if np.linalg.norm(rv)>.01 else np.array([0.,0.,1.])
        Q=M[:3,:3];pc=pts[np.concatenate(tips)]@Q.T+M[:3,3];near=tree.compute_closest_points(tensor(pc),nthreads=1);normal=near['primitive_normals'].numpy()@Q;C=normal.T@normal;axis=np.linalg.eigh(C)[1][:,-1];side=np.cross(vertical,axis)
        if np.linalg.norm(side)<.25:side=np.cross(vertical,np.eye(3)[abs(vertical).argmin()])
        side=unit(side);face=unit(np.cross(side,vertical))
        pars=np.r_[np.zeros((1,5)),rng*np.array([.11,.30 if hinge_near else .08,.006,.9 if hinge_near else .52,.48])]
        early=[]
        for chunk in np.array_split(pars,18):
            rot=R.from_rotvec(chunk[:,3,None]*face+chunk[:,4,None]*side).as_matrix()
            offset=chunk[:,0,None]*vertical+chunk[:,1,None]*side+chunk[:,2,None]*face
            p=(pts-pivot)@rot.transpose(0,2,1)+pivot+offset[:,None]
            vv=p@M[:3,:3].T+M[:3,3];sd=tree.compute_signed_distance(tensor(vv.reshape(-1,3)),nthreads=2,nsamples=3).numpy().reshape(vv.shape[:2])
            distances=np.stack([np.partition(abs(sd[:,i]),2,axis=1)[:,2]*1000 for i in tips],1)
            gap=np.sort(distances,axis=1)[:,1] if mode=='push' else np.maximum(distances[:,0],distances[:,1:].min(1));score=5*gap+9*np.maximum(0,-sd.min(1)*1000-1)
            housing=np.zeros(len(chunk))
            for t in window[[0,4,-1]]:
                A=B[t]@H[t];v=p@A[:3,:3].T+A[:3,3];ds=shelltree.compute_signed_distance(tensor(v.reshape(-1,3)),nthreads=2,nsamples=3).numpy().reshape(v.shape[:2])
                housing=np.maximum(housing,np.maximum(0,1-ds.min(1)*1000))
            score+=10*housing+.012*np.linalg.norm(offset,axis=1)*1000
            if hinge_near:
                origin=(rot@(ws[:3,3]-pivot)[:,None])[:,:,0]+pivot+offset
                world=origin@H[a:b,:3,:3].transpose(0,2,1)+H[a:b,None,:3,3]
                acc=np.percentile(np.linalg.norm(np.diff(world,n=2,axis=0),axis=2),99,axis=0)*1000
                score+=3.3*acc+22*np.maximum(0,acc-10)

            for j in np.argsort(score)[:5]:early.append((score[j],chunk[j],rot[j],offset[j]))
        for score,par,rot,off in sorted(early,key=lambda v:v[0])[:18]:
            frame=ws.copy();frame[:3,:3]=rot@ws[:3,:3];frame[:3,3]=rot@(ws[:3,3]-pivot)+pivot+off
            goal=H@frame;mix=ease((fr-a+24)/24)*ease((b+17-fr)/18);anchor=np.clip(fr,a,b-1);delta=np.linalg.solve(W[anchor],goal[anchor]);ww=W.copy();ww[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(delta[:,:3,:3]).as_rotvec()*mix[:,None]).as_matrix();ww[:,:3,3]+=(W[:,:3,:3]@(delta[:,:3,3]*mix[:,None])[:,:,None])[:,:,0]
            y=x.copy();realize(y,g,s,ww);fingers(y,js,x[seed,js,:3,:3],mix);gg=fk(y,prior['parents'],z['world_transform']);viol=0;gaps=[];house=0.;depth=0.
            for t in np.unique(np.r_[max(0,a-8),max(0,a-4),a-1,window,min(n-1,b+4)]):
                pp=sk.points(gg[t]);v=pp*.001@B[t,:3,:3].T+B[t,:3,3];ss=shelltree.compute_signed_distance(tensor(v),nthreads=1,nsamples=3).numpy()
                house=max(house,-1000*float(ss.min()));sc,X=tar(t);u=pp*.001@X[:3,:3].T+X[:3,3];dg=sc.compute_signed_distance(tensor(u),nthreads=1,nsamples=3).numpy();depth=max(depth,-1000*float(dg.min()))
                if a<=t<b:
                    good,npad,gap=contact(pp,sk,sc,X,mode);viol+=int(npad<2 if mode=='push' else not good);gaps.append(gap)
            acc=np.linalg.norm(np.diff(gg[:,w,:3,3],n=2,axis=0),axis=1)*1000
            loss=100*viol+8*max(0,depth-1.4)+9*max(0,house-1.5)+np.quantile(acc,.99)+.002*score
            if hinge_near:loss+=18*max(0,np.quantile(acc,.99)-10)
            allchoices.append((loss,seed,par,frame,y,dict(missed=viol,door_depth=depth,housing_depth=house)))
    if not allchoices:return
    loss,seed,par,frame,y,metrics=min(allchoices,key=lambda item:item[0]);out=folder/variant/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));(out/'config.json').write_text(json.dumps(dict(key=k,parent=parent,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),seed_frame=int(seed),slide=par.tolist(),reference=frame.tolist(),screen=metrics)))
    evaluate(k,variant);assess((variant,k));audit(k,variant);witnesses(k,variant);print(k,metrics,summarize(k,variant)['geometry_reasons'],flush=True)
    if hinge_near:
        from door_pressure import measure
        print(k,variant,measure(k,variant),flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.door-slide-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    ks=[k for k in plan if 'microwave' in k and not k.startswith('heat_') and plan[k]['variant']!='outward_push']
    with ProcessPoolExecutor(4) as p:list(p.map(safe,ks))
