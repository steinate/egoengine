"""A passive one-axis drawer with its authored lower travel limit and an unactuated compressible stop."""
from drawer_free import *
from slider_beam import pressure_lookup,realize,ease,appliance
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from render_queue import render
V='overnight_end_stop'
def step(x,v,force,k,mu,stop,dt):
    # Normal force exists only in compression, with passive dissipation on the inbound stroke.
    reaction=np.where(x>stop,np.maximum(0.,k*(x-stop)+5.0*v),0)
    v=v+(force-reaction-5.5*v)*dt/.6
    v=np.sign(v)*np.maximum(0,abs(v)-mu*dt/.6)
    return x+v*dt,v
def integrate(base,truth,stiff,stop,mu,hand):
    n=len(base);x=v=0.;trace=[0.];hits=[];forcepeak=0.;dt=1/480
    for f in range(1,n):
        touched=False
        for i in range(1,17):
            raw=base[f-1]+(base[f]-base[f-1])*(i/16.)-x
            f0=3.*np.minimum(1.,np.where((raw>-.0012)&(raw<.009),raw+.0012,0.).sum(1)*95)
            force=f0.sum() if hand else 0.;forcepeak=max(forcepeak,force);touched|=force>.05
            x,v=step(x,v,force,stiff,mu,stop,dt)
        trace.append(float(x));hits.append(bool(touched))
    return np.array(trace),np.array(hits),float(forcepeak)
def beam(base,ref,a,b,stiff,stop,mu):
    n=len(ref);dt=1/480;opts=np.arange(-8.,8.05,.4)*.001;opts[np.argmin(abs(opts))]=0;dx=base-ref[:,None,None];q=np.zeros(1);speed=q.copy();lp=q.copy();lpp=q.copy();score=q.copy();hist=q[:,None];rate=np.gradient(ref)*30
    for f in range(1,n):
        use=opts if a-9<=f<=b+5 else np.array([0.]);aa,bb=np.broadcast_arrays(lp[:,None],use[None]);old=aa.ravel();adv=bb.ravel();m=len(use);x=np.repeat(q,m);v=np.repeat(speed,m);hit=np.zeros(len(v),bool);peak=np.zeros(len(v))
        grid,tab=pressure_lookup(dx[f-1],dx[f],mu,use)
        for i in range(1,17):
            u=i/16.;z=(old+ref[f-1])*(1-u)+(adv+ref[f])*u-x;force=np.interp(z,grid,tab[i-1],left=0,right=0);hit|=force>.05;peak=np.maximum(peak,force);x,v=step(x,v,force,stiff,mu,stop,dt)
        err=(x-ref[f])*1000;delta=(adv-old)*1000;cost=np.repeat(score,m)+(.9 if f<b else 2.5)*err**2+.015*((v-rate[f])*1000)**2+2.5*delta**2+5.3*((adv-2*old+np.repeat(lpp,m))*1000)**2+.21*(adv*1000)**2
        if abs(ref[f]-ref[f-1])>.00015:cost+=180*~hit
        if f<a:cost+=4*err**2
        cost+=2*np.maximum(0.,peak-8)**2
        labels=np.stack([np.rint(err/.5),np.rint(v/.009),np.rint(adv/.00065)],1);order=np.argsort(cost);_,ix=np.unique(labels[order],axis=0,return_index=True);keep=order[np.sort(ix)[:60]];par=keep//m
        score=cost[keep];q=x[keep];speed=v[keep];lpp=lp[par];lp=adv[keep];hist=np.c_[hist[par],lp]
    return hist[np.argmin(score)]
def fit(k='push_the_storagefurniture_left_arm_top'):
    parent='overnight_matched_panel';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);e,Q,field,ref,drift=rig(k);a,b=e['start'],e['end_exclusive'];s=e['side'][0].upper();w=names.index(s+'_Hand');W=G[:,w];sk=skins[s];ids=np.stack([pad[np.linspace(0,len(pad)-1,48,dtype=int)] for pad in sk.tip]);t=np.arange(len(x));q=np.load(run/'a1-articulation'/k/'q-tracked.npy');assert max(abs(ref-(q[0]-q)))<1e-5
    # Verify the moving (non-locked) USD joint lower limit directly.
    from pxr import UsdPhysics
    cfg=read(Path(specs[k]['input']['original'])/'scene-check.json')['joint_fit'];model=np.load(cfg['cache']);st=Usd.Stage.Open(str(model['asset']));joints=[p for p in st.Traverse() if p.IsA(UsdPhysics.PrismaticJoint) and p.GetAttribute('physics:upperLimit').Get()>0];assert len(joints)==1;lo=float(joints[0].GetAttribute('physics:lowerLimit').Get());assert abs(lo)<1e-9;stop=float(q[0])-lo
    onset=np.where(np.abs(ref)>0.0015)[0];first=min(a,int(onset[0])) if len(onset) else a;best=None
    def coords(y):
        g=fk(y,prior['parents'],z['world_transform']);pts=np.stack([sk.points(h)[ids] for h in g])*.001@Q;return pts,pts[...,2]-field(pts[...,:2])
    def test(p,base,stiff,mu,hand):
        trace,hit,peak=integrate(base,ref,stiff,stop,mu,hand);err=(trace-ref)*1000;moving=abs(np.diff(ref))>.00015;cov=hit[moving].mean();pre=abs(err[:a+1]).max();rms=(err@err/len(err))**.5;gap=base-ref[:,None,None];count=((abs(gap)<.003).sum(2)>=3).sum(1)
        return dict(final_mm=round(trace[-1]*1000,2),reference_mm=round(ref[-1]*1000,2),rmse_mm=round(rms,2),pre_error_mm=round(pre,2),contact_fraction=round(cov,3),two_pads=int(np.sum(count[a:b]>=2)),window=b-a,peak_N=round(peak,2),stiffness=stiff,brake=mu,hand=hand,passed=bool(hand and abs(err[-1])<10 and rms<8 and pre<4 and cov>=.88 and np.mean(count[a:b]>=2)>.88))
    for early in (first,max(1,first-8),max(1,first-17)):
        u=ease((t-early+19)/19)*ease((a+8-t)/9);y0=x.copy();seed=W.copy();refw=W[a].copy();refpos=refw[:3,3]+(ref-ref[a])[:,None]*Q[:,2];seed[:,:3,3]=W[:,:3,3]*(1-u[:,None])+refpos*u[:,None];seed[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(W[:,:3,:3].transpose(0,2,1)@refw[:3,:3]).as_rotvec()*u[:,None]).as_matrix();realize(y0,G,s,seed)
        # Load the same native hand shape progressively before the onset.
        for name in [s+'_'+d+str(i) for d in DIGITS for i in (1,2,3)]:
            j=names.index(name);r0=y0[:,j,:3,:3];y0[:,j,:3,:3]=r0@R.from_rotvec(R.from_matrix(r0.transpose(0,2,1)@x[a,j,:3,:3]).as_rotvec()*u[:,None]).as_matrix()
        g0=fk(y0,prior['parents'],z['world_transform']);_,bs=coords(y0);corr=beam(bs,ref,early,b,1400.,stop,.9)
        for sigma in (0.,.65):
            yy=y0.copy();advance=gaussian_filter1d(corr,sigma) if sigma else corr;target=g0[:,w].copy();target[:,:3,3]+=advance[:,None]*Q[:,2];realize(yy,g0,s,target);pts,base=coords(yy);tests=[test(pts,base,stiff,mu,hand) for stiff,mu,hand in ((1400.,.9,True),(900.,.9,True),(2200.,.9,True),(1400.,.5,True),(1400.,.9,False))];nom=tests[0];rank=(not nom['passed'],sum(not d['passed'] for d in tests[:4]),nom['rmse_mm']+nom['pre_error_mm']+abs(nom['final_mm']-nom['reference_mm'])+.35*(b-a-nom['two_pads']))
            if best is None or rank<best[0]:best=rank,yy,dict(earlier_contact_from=int(early),stiffness_anchor='authored lower travel limit at q=0, spring constant sensitivity only; no installed target-position drive',stop_mm=stop*1000,stiffness_N_per_m=1400.,usd_joint=str(joints[0].GetPath()),material=cfg['cache'],window=[a,b],normal_shift_m=advance.tolist(),tests=tests)
    _,y,c=best;out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));c.update(key=k,parent=parent,parent_sha=sha(src),solver_sha=sha(__file__),worker=sha(out/'worker.npz'),worker_sha256=sha(out/'worker.npz'));(out/'config.json').write_text(json.dumps(c));d=HERE/'drawer_stop'/V;d.mkdir(exist_ok=True,parents=True);(d/(k+'.json')).write_text(json.dumps(c));evaluate(k,V);assess((V,k));appliance.audit(k,V);print(k,c['tests'],summarize(k,V)['geometry_reasons'],flush=True)
    if c['tests'][0]['passed'] and not summarize(k,V)['geometry_reasons']:render(k,V)
if __name__=='__main__':fit()
