"""Discover anatomical hand support planes with multiple actual distal patches and push a passive leaf."""
from door_pressure import *
from appliance import shell,audit
from appliance_witness import check as witnesses
from lock import realize,ease,fingers
from grade import limits
from scipy.stats import qmc
V='overnight_palm_press'
def basis(a,b):
    a=unit(a);b=unit(b-a*(a@b));return np.stack((a,b,np.cross(a,b)),axis=1)
def solve(k):
    if plan[k]['freeze']:return
    geo=geometry(k);e,truth,S,c,Q,fields,w,fiterr=geo;s=e['side'][0].upper();a=e['start'];b=e['end_exclusive'];mid=(a+b)//2;fr=np.arange(len(truth));sk=skins[s];wr=names.index(s+'_Hand');js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
    srcv='overnight_door_surface_slide' if worker_path(k,'overnight_door_surface_slide').is_file() else plan[k]['variant']
    src=worker_path(k,srcv);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);W=G[:,wr];gg=G[mid]
    gup=Geometry(run,dict(specs[k]['input'],key=k));tree,MX=target_for(gup,e,z)(mid);H=material(gup,e,z);H=H@np.linalg.inv(H[mid]);shelltree,B=shell(k)
    zaxis=Q[:,2];rot=R.from_rotvec(zaxis*truth[mid]).as_matrix();basisw=np.linalg.inv(S[mid])[:3,:3]@rot@Q
    eye=np.load(run/'a1-camera-release/published'/k/plan[k]['view']/'extrinsics.npz')
    desired=unit(basisw[:,1])*np.sign(truth[b-1]-truth[a]);orth=basisw[:,2];index=[np.linspace(0,len(u)-1,36,dtype=int) for u in sk.tip];ids=[u[j] for u,j in zip(sk.tip,index)]
    palm=[];dirs0=qmc.Sobol(2,scramble=True,seed=629).random_base2(8);phi=dirs0[:,0]*2*np.pi;zs=2*dirs0[:,1]-1;dirs=np.c_[np.cos(phi)*np.sqrt(1-zs*zs),np.sin(phi)*np.sqrt(1-zs*zs),zs]
    for openness in (0.,.35,.65,1.):
        y=x[mid:mid+1].copy();fingers(y,js,prior['rest'][js,:3,:3],np.array([openness]));gg=fk(y,prior['parents'],z['world_transform'])[0];pw=sk.points(gg)*.001
        if crossings(pw*1000,sk,gg,s):continue
        P=(pw-W[mid,:3,3])@W[mid,:3,:3];D=P@dirs.T;peaks=D.max(0);Dkeep=np.stack([np.partition(D[u],-3,axis=0)[-3] for u in sk.tip]);gaps=peaks-Dkeep;rank=np.sort(gaps[1:],axis=0)
        v=rank[1]*5+rank[2]*1.5+rank[0];best=sorted(np.argsort(v)[:20],key=lambda i:v[i]);chosen=[]
        for j in best:
            if any(dirs[j]@dirs[i]>.95 for i in chosen):continue
            chosen.append(j);front=P[(peaks[j]-D[:,j])<.002].mean(0)
            palm.append((P,dirs[j],front,y[0,js,:3,:3].copy(),float(openness),float(v[j])))
    rng=qmc.Sobol(3,scramble=True,seed=34).random_base2(6);lo,hi=fields[0].grid[1][[0,-1]];trial=[]
    for P,direction,pt,frot,openness,score in palm:
        sec=unit(np.eye(3)[abs(direction).argmin()]-direction*direction[abs(direction).argmin()])
        for j,draw in enumerate(rng):
            xx=(.32+.58*draw[0])*w;zz=lo+(.10+.80*draw[1])*(hi-lo);angle=draw[2]*np.pi*2;face=fields[0 if truth[b-1]>truth[a] else 1]([xx,zz])
            if not np.isfinite(face).all():continue
            ptworld=(np.linalg.inv(S[mid])@(np.r_[c+rot@Q@np.array([xx,float(face[0]),zz]),1.]))[:3]
            orn=basis(desired,orth*np.cos(angle)+basisw[:,0]*np.sin(angle))@basis(direction,sec).T;origin=ptworld-orn@pt;world=P@orn.T+origin
            # Neighbouring protrusions (handles and bezels) can invalidate an otherwise planar grasp.
            dx=tree.compute_signed_distance(tensor(world@MX[:3,:3].T+MX[:3,3]),nthreads=1,nsamples=3).numpy();bg=shelltree.compute_signed_distance(tensor(world@B[mid,:3,:3].T+B[mid,:3,3]),nthreads=1,nsamples=3).numpy();gaps=sorted(np.partition(abs(dx[u]),2)[2]*1000 for u in sk.tip[1:])
            if gaps[1]>4.5 or dx.min()<-.004 or bg.min()<-.002:continue
            val=gaps[1]+.5*gaps[2]+3*max(0,-dx.min()*1000-.7)+np.linalg.norm(origin-W[mid,:3,3])*10+1.5*R.from_matrix(orn.T@W[mid,:3,:3]).magnitude()
            anchor=np.eye(4);anchor[:3,:3]=orn;anchor[:3,3]=origin;trial.append((float(val),anchor,frot,dict(orient=direction.tolist(),openness=openness,radial=xx,height=zz,twist=angle)))
    if not trial:print(k,'no accessible planar fit',flush=True);return
    print(k,'anatomical planes',len(trial),flush=True);mix=ease((fr-a+27)/27)*ease((b+18-fr)/19);candidates=[];short=np.unique(np.r_[max(0,a-4),a,np.linspace(a,b-1,8,dtype=int),min(len(x)-1,b+4)]);J=[names.index(s+'_'+bn) for bn in ('Upperarm','Forearm','Hand')]
    for _,anchor,frot,par in sorted(trial,key=lambda v:v[0])[:64]:
        goal=H@anchor;diff=np.linalg.solve(W,goal);ref=np.clip(fr,a,b-1);dest=W.copy();dest[:,:3,3]+=(W[:,:3,:3]@(diff[ref,:3,3]*mix[:,None])[:,:,None])[:,:,0];dest[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(diff[ref,:3,:3]).as_rotvec()*mix[:,None]).as_matrix();y=x.copy();realize(y,G,s,dest);fingers(y,js,frot,mix);gg=fk(y,prior['parents'],z['world_transform'])
        hit=[];deep=0.;clear=0.
        for t in short:
            p=sk.points(gg[t]);sc,inv=target_for(gup,e,z)(int(t));dg=sc.compute_signed_distance(tensor(p*.001@inv[:3,:3].T+inv[:3,3]),nthreads=1,nsamples=3).numpy();ds=shelltree.compute_signed_distance(tensor(p*.001@B[t,:3,:3].T+B[t,:3,3]),nthreads=1,nsamples=3).numpy();deep=max(deep,-1000*dg.min());clear=max(clear,-1000*ds.min())
            if a<=t<b:hit.append(contact(p,sk,sc,inv,'push')[1])
        angles=R.from_matrix((prior['rest'][J,:3,:3].transpose(0,2,1)@y[:,J,:3,:3]).reshape(-1,3,3)).magnitude().reshape(len(y),3)*180/np.pi;violation=np.maximum(0,angles-[limits(names[j])[0] for j in J]).max()
        val=12*max(0,deep-2)+12*max(0,clear-2)+7*(3-np.percentile(hit,25))+5*violation+1000*np.linalg.norm(gg[short,wr,:3,3]-dest[short,:3,3],axis=1).max();candidates.append((val,dest,frot,par))
    best=None
    for base,dest,frot,par in sorted(candidates,key=lambda v:v[0])[:9]:
        for bias in (-.00065,0,.0008):
            goal=dest.copy();dir=(H[:,:3,:3]@desired[:,None])[:,:,0];unloaded=ease((a-fr)/10)+ease((fr-b+1)/10);goal[:,:3,3]+=dir*(mix*(bias-.009*unloaded))[:,None];y=x.copy();realize(y,G,s,goal);fingers(y,js,frot,mix);gg=fk(y,prior['parents'],z['world_transform']);P=np.stack([sk.points(g)[ids]*.001 for g in gg]);P=((P@S[:,None,:3,:3].transpose(0,1,3,2)+S[:,None,None,:3,3])-c)@Q;tst=simulate(P,fields,truth,a,b,w,.35,.012,True);score=base+2*abs(tst['final_deg']-tst['signal_deg'])+3*tst['rmse_deg']+6*tst['precontact_peak_deg']+30*(1-tst['contact_fraction'])
            if best is None or score<best[0]:best=(score,y,par,bias,tst)
    _,y,par,bias,tst=best;out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));(out/'config.json').write_text(json.dumps(dict(key=k,parent=srcv,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),palm_support_plane=par,soft_pad_bias_m=bias,simulation=tst)))
    evaluate(k,V);assess((V,k));audit(k,V);witnesses(k,V);print(k,measure(k,V),summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.door-palm-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,[k for k in plan if k.startswith('close_the_microwave')]))
