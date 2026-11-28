"""Locate accessible finger-pad contact patches on a moving door in hinge coordinates."""
from door_pressure import *
from drawer_panel import basis
from lock import fingers,realize,ease
from scipy.ndimage import distance_transform_edt,gaussian_filter1d
from scipy.stats import qmc
from grade import limits
import appliance,appliance_witness
V='overnight_hinge_faces'
def solve(k):
    e,truth,static,c,Q,sur,width,fit_error=geometry(k)
    s=e['side'][0].upper();sk=skins[s];a,b=e['start'],e['end_exclusive'];mid=(a+b)//2
    srcv='overnight_free_reach'
    if not worker_path(k,srcv).is_file():srcv=plan[k]['variant']
    src=worker_path(k,srcv);z=dict(np.load(src));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);fr=np.arange(len(x));w=names.index(s+'_Hand');W=g[:,w]
    arm=[names.index(s+'_'+p) for p in ('Upperarm','Forearm','Hand')];js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
    idx=np.stack([pad[np.linspace(0,len(pad)-1,36,dtype=int)] for pad in sk.tip])
    J=np.tile(np.eye(4),(len(x),1,1));J[:,:3,:3]=Q@R.from_rotvec(np.c_[fr*0,fr*0,truth]).as_matrix();J[:,:3,3]=c
    T=np.linalg.solve(static,J);inv=np.linalg.inv(T);M=T[mid]
    shell,S=appliance.shell(k);tar=target_for(Geometry(run,dict(specs[k]['input'],key=k)),e,z)
    tree,H=tar(mid);padmesh=np.unique(np.r_[np.arange(len(sk.coef))[::3],idx.ravel()])
    rng=np.random.default_rng(872);field=sur[0];values=field.values
    # Reject outer seams and holes; choose surfaces with substantial torque arm about the vertical hinge.
    xx,zz=np.meshgrid(*field.grid,indexing='ij')
    flat=np.isfinite(values)&np.isfinite(sur[1].values)&(xx>width*.34)
    flat&=(distance_transform_edt(flat,sampling=[np.diff(j).mean() for j in field.grid])>.010)
    ix=np.argwhere(flat)
    if not len(ix):raise ValueError('no visible door-front samples')
    chosen=ix[rng.choice(len(ix),min(len(ix),80),replace=False)];r,z0=chosen.T
    anchors=np.stack((xx[r,z0],values[r,z0],zz[r,z0]),axis=-1)@M[:3,:3].T+M[:3,3]
    sid,push,top=M[:3,:3].T
    vec=qmc.Sobol(2,scramble=True,seed=39).random_base2(9);el=2*vec[:,1]-1;az=vec[:,0]*2*np.pi
    dirs=np.c_[np.sqrt(1-el*el)*np.cos(az),np.sqrt(1-el*el)*np.sin(az),el];options=[]
    for m,v in enumerate(qmc.Sobol(5,scramble=True,seed=38).random_base2(6)*2-1):
        y=x[mid:mid+1].copy();fingers(y,js,prior['rest'][js,:3,:3],np.array([m%7/6]));rot=np.zeros((15,3));rot[:,2]=np.repeat(v*.34,3)*np.tile([.5,.8,.7],5);y[0,js,:3,:3]=y[0,js,:3,:3]@R.from_rotvec(rot).as_matrix()
        gg=fk(y,prior['parents'],z['world_transform'])[0];P=sk.points(gg)*.001
        if crossings(P*1000,sk,gg,s):continue
        local=(P-W[mid,:3,3])@W[mid,:3,:3];proj=local@dirs.T
        peak=proj.max(0);tip=np.stack([np.partition(proj[i],-3,axis=0)[-3] for i in idx]);gap=np.sort(peak-tip,axis=0)
        normals=[]
        for j in np.argsort(4*gap[1]+gap[2]):
            if gap[1,j]>.002:break
            if any(dirs[j]@u>.92 for u in normals):continue
            d=dirs[j];normals.append(d);front=local[proj[:,j]>peak[j]-.0011].mean(0);alt=np.eye(3)[np.argmin(abs(d))]
            for roll in np.linspace(-np.pi,np.pi,10,endpoint=False):
                R0=basis(push,np.cos(roll)*top+np.sin(roll)*sid)@basis(d,alt).T
                change=R.from_matrix(W[mid,:3,:3].T@R0).magnitude()
                if change>2.65:continue
                for p in rng.choice(len(anchors),12,replace=False):
                    t=anchors[p]-R0@front;world=local@R0.T+t
                    coords=(world-M[:3,3])@M[:3,:3];dep=coords[:,1]-field(coords[:,[0,2]])
                    if not np.isfinite(dep[idx]).any():continue
                    corr=-np.nanmax(dep)-.00015
                    if abs(corr)>.0055:continue
                    t=t+corr*push;world+=corr*push
                    td=np.sort(np.nan_to_num(abs(dep[idx]+corr),nan=.1),axis=1)[:,2];gaps=np.sort(td)
                    if gaps[1]>.0024:continue
                    geom=2500*gaps[1]+1000*min(.015,gaps[2])+12*np.linalg.norm(t-W[mid,:3,3])+1.3*change
                    if len(options)>80 and geom>options[-1][0]:continue
                    if shell.compute_signed_distance(tensor(world[padmesh]@S[mid,:3,:3].T+S[mid,:3,3]),nthreads=1,nsamples=3).numpy().min()<-.002:continue
                    anc=np.eye(4);anc[:3,:3]=R0;anc[:3,3]=t
                    options.append((geom,inv[mid]@anc,y[0,js,:3,:3].copy(),int(p),td))
                    if len(options)>110:options.sort(key=lambda q:q[0]);options=options[:80]
            if len(normals)>=3:break
    if not options:raise ValueError('no accessible two-pad pose')
    mix=ease((fr-a+25)/25)*ease((b+21-fr)/22);TS=np.unique(np.r_[max(0,a-12),a,np.linspace(a,b-1,10,dtype=int),min(len(x)-1,b+10)])
    mfore=appliance.mesh_model(s,'forearm')[::4];pool=[]
    for val,anc,frot,p,td in sorted(options,key=lambda q:q[0])[:100]:
        goal0=T@anc
        delta=np.linalg.solve(W,goal0);delta[:a]=delta[a];delta[b:]=delta[b-1]
        goal=W.copy();goal[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(delta[:,:3,:3]).as_rotvec()*mix[:,None]).as_matrix();goal[:,:3,3]+=(W[:,:3,:3]@(delta[:,:3,3]*mix[:,None])[:,:,None])[:,:,0]
        y=x.copy();realize(y,g,s,goal);fingers(y,js,frot,mix);gg=fk(y[TS],prior['parents'],z['world_transform'])
        damage=0.;miss=0
        for f,G in zip(TS,gg):
            hand=sk.points(G)*.001;fore=mfore@G[:,:3,:].transpose(0,2,1).reshape(-1,3);A=np.r_[hand[padmesh],fore];dist=shell.compute_signed_distance(tensor(A@S[f,:3,:3].T+S[f,:3,3]),nthreads=1,nsamples=3).numpy()
            damage=max(damage,-min(dist)*1000)
            if a<=f<b:
                l=(hand[idx]-T[f,:3,3])@T[f,:3,:3];ds=np.sort(np.nan_to_num(abs(l[...,1]-field(l[...,::2])),nan=.1),axis=1)[:,2]
                miss+=int((ds<.003).sum()<2)
        angle=np.rad2deg(R.from_matrix((prior['rest'][arm,:3,:3].transpose(0,2,1)@y[TS][:,arm,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(TS),3)
        loss=val+.6*np.maximum(0,angle-[limits(names[i])[0]-1 for i in arm]).max()+10*max(0,damage-1)+8*miss
        pool.append((loss,anc,goal,frot,p,td))
    rates=np.gradient(truth,1./30);tau=np.maximum(.001,.012+.026*rates+.35*width**2/3*np.gradient(rates,1./30));best=None
    for val,anc,goal,frot,p,td in sorted(pool,key=lambda pp:pp[0])[:6]:
        y=x.copy();realize(y,g,s,goal);fingers(y,js,frot,mix);gg=fk(y,prior['parents'],z['world_transform']);hand=np.stack([sk.points(G)[idx]*.001 for G in gg]);l=(hand-T[:,None,None,:3,3])@T[:,None,:3,:3]
        dep=np.nan_to_num(l[...,1]-field(l[...,::2]),nan=-1);adv=-dep.max(axis=(1,2))-.0012;lo=adv-.003;hi=adv+.010
        for _ in range(14):
            q=(lo+hi)/2;f=np.maximum(0,dep+q[:,None,None]+.0012)*320;f*=np.minimum(1,4/np.maximum(1.e-9,f.sum(2)))[:,:,None];small=(f*l[...,0]).sum((1,2))<tau
            lo=np.where(small,q,lo);hi=np.where(small,hi,q)
        for seat in [-.0004,0.,.0004]:
            shift=np.clip((lo+hi)/2+seat,-.025,.025);shift[:a]=np.minimum(shift[:a],adv[:a]-.0005);shift=gaussian_filter1d(shift*mix,.85)
            dest=goal.copy();dest[:,:3,3]+=shift[:,None]*T[:,:3,1];yy=x.copy();realize(yy,g,s,dest);fingers(yy,js,frot,mix);G=fk(yy,prior['parents'],z['world_transform']);P=np.stack([sk.points(h)[idx]*.001 for h in G]);PP=((P@static[:,None,:3,:3].transpose(0,1,3,2)+static[:,None,None,:3,3])-c)@Q
            result=simulate(PP,sur,truth,a,b,width,.35,.012,True);cost=val+50*(not result['passed'])+25*(1-result['contact_fraction'])+result['rmse_deg']+abs(result['final_deg']-result['signal_deg'])
            if best is None or cost<best[0]:best=(cost,yy,dict(material_wrist=anc.tolist(),finger_rotations=frot.tolist(),pad_gaps_mm=(1000*td).tolist(),seating_m=shift.tolist(),reference_patch=anchors[p].tolist(),reference_frame=mid,nominal=result))
    _,pose,cfg=best;out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=pose));cfg.update(parent=srcv,parent_sha256=sha(src),solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'));(out/'config.json').write_text(json.dumps(cfg))
    evaluate(k,V);assess((V,k));appliance.audit(k,V);appliance_witness.check(k,V);print(k,measure(k,V),summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,['close_the_microwave_right_arm_part1','close_the_microwave_right_arm','close_the_microwave_left_arm_part1']))
