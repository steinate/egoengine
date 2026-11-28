"""Keep one distal pad resting on the measured panel throughout the end of the push."""
from slider_pad_sharing import *
from render_queue import render
def fit(k='push_the_storagefurniture_right_arm_middle'):
    parent='overnight_drawer_finish';v='overnight_drawer_grazing';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];e,Q,field,truth,_=rig(k);a,b=e['start'],e['end_exclusive'];s='R';sk=skins[s];target=target_for(Geometry(run,dict(specs[k]['input'],key=k)),e,z);n=len(x);fr=np.arange(n);ts=np.arange(b-14,min(n,b+7));idx=np.stack([p[np.linspace(0,len(p)-1,48,dtype=int)] for p in sk.tip]);goals=[target(int(f)) for f in ts];candidates=[]
    for digit in (1,2,3,0,4):
        ids=[names.index(s+'_'+DIGITS[digit]+str(j)) for j in (1,2,3)];pad=sk.tip[digit][::2]
        for desired in (.0025,.0017):
            y=x.copy()
            for it in range(10):
                gg=fk(y,prior['parents'],z['world_transform']);forward=np.zeros((n,3,3))
                for i,f in enumerate(ts):
                    P=sk.points(gg[f])[pad]*.001;tree,M=goals[i];pc=P@M[:3,:3].T+M[:3,3];closest=tree.compute_closest_points(tensor(pc),nthreads=1)['points'].numpy()
                    vv=(closest-pc)@M[:3,:3];dist=np.linalg.norm(vv,axis=1);near=np.argsort(dist)[:max(6,len(pad)//6)];vec=vv[near]/np.maximum(1.e-7,dist[near,None]);del0=np.maximum(0.,dist[near]-desired);J=np.concatenate([np.cross(P[near]-gg[f,j,:3,3],vec)@gg[f,j,:3,:3] for j in ids],axis=1)
                    delta=np.linalg.solve(J.T@J+np.eye(9)*.00012,J.T@del0)
                    forward[f]=np.clip(delta.reshape(3,3),-.05,.05)*.68
                mix=ease((fr-b+14)/7)*(1-ease((fr-b+1)/7));q=gaussian_filter1d(forward,.9,axis=0)*mix[:,None,None];y[:,ids,:3,:3]=y[:,ids,:3,:3]@Rotation.from_rotvec(q.reshape(-1,3)).as_matrix().reshape(n,3,3,3)
                if it not in (2,5,9):continue
                gg=fk(y,prior['parents'],z['world_transform']);missing=0;cross=0;intr=0.
                for i,f in enumerate(ts):
                    P=sk.points(gg[f]);sc,M=goals[i];missing+=int(f<b and contact(P,sk,sc,M,'push')[1]==0);cross+=int(bool(crossings(P,sk,gg[f],s)))
                    signed=sc.compute_signed_distance(tensor(P*.001@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy();intr=max(intr,float(-1000*signed.min()))
                P=np.stack([sk.points(g)[idx] for g in gg])*.001@Q;bs=np.ascontiguousarray(P[...,2]-field(P[...,:2]));h=np.zeros(n);hits=np.zeros(n-1);fn(bs,np.zeros(n),n,5,48,.9,h,hits);er=(h-truth)*1000;pre=np.max(abs(er[:a+1]));rms=np.sqrt(np.mean(er**2));cov=hits[abs(np.diff(truth))>.00015].mean();end=abs(er[-1])
                rank=(int(cov<.88)+int(end>=10)+int(rms>=8)+int(pre>=4)+int(missing>0)+int(cross>0)+int(intr>3.8),20*missing+15*cross+10*max(0,intr-2.)+70*max(0,.88-cov)+2*max(0,end-8)+.12*end)
                candidates.append((rank,y.copy(),dict(digit=DIGITS[digit],desired_gap_mm=desired*1000,iterations=it+1,missing=missing,crossings=cross,depth_mm=intr,passive_endpoint_error_mm=end,coverage=cov)))
    _,y,rec=min(candidates,key=lambda c:c[0]);d=folder/v/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=y));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'),grazing=rec)))
    evaluate(k,v);assess((v,k));appliance.audit(k,v);measure(k,v);q=summarize(k,v);print(rec,q['geometry_reasons'],flush=True)
    if not q['geometry_reasons'] and read(HERE/'drawer_free'/v/(k+'.json'))['trials']['0.9-1']['passed']:render(k,v)
