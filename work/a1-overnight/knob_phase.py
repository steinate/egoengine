"""Adjust a passive knob grasp using dense native pads, keeping hand pose and force aligned before rotation."""
from knob_fit import *
import ctypes as ct
V='overnight_knob_phase'
def simulator(model,areas,slices):
    e,truth,axis,c,radius,residual,M,field=model
    func=ct.CDLL(str(HERE/'knob_rollout.so')).rollout
    ptr=ct.c_void_p;func.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr,ct.c_double,ptr,ptr,ptr,ptr,ptr,ptr,ct.c_double,ptr,ptr];func.restype=ct.c_double
    d=lambda v:np.ascontiguousarray(v,dtype='float64')
    grid=d(field.values);dims=np.array(grid.shape[:3],np.int32);low=d([r[0] for r in field.grid]);dx=d([r[1]-r[0] for r in field.grid])
    areas=d(areas);dig=np.empty(len(areas),np.int32)
    for j,sl in enumerate(slices):dig[sl]=j
    axis=d(axis);c=d(c)
    def solve(points,mu=.65):
        p=d(points);hist=np.empty(len(p));hit=np.empty(len(p)-1,np.int32)
        args=[r.ctypes.data for r in [p,axis,c,grid,dims,low,dx,areas,dig,hist,hit]]
        peak=func(len(p),p.shape[1],*args[:3],radius,*args[3:9],mu,*args[9:]);return hist,hit.astype(bool),peak
    return solve
def solve(k):
    v='overnight_knob_wrench';src=worker_path(k,v);model=rig(k);e,truth,axis,c,radius,_,M,field=model;a,b=e['start'],e['end_exclusive']
    z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);s=e['side'][0].upper();W=G[:,names.index(s+'_Hand')];pts,ar,sl=pad_points(k,z,G,M,1000);sim=simulator(model,ar,sl);n=len(x);t=np.arange(n)
    native=run_trial(pts,axis,c,radius,field,.65,True,area=ar,slices=sl);base,hit,peak=sim(pts)
    err=float(np.max(abs(base-native[0])));assert err<.0003 and np.array_equal(hit,native[1]),(err,k)
    mat=np.linalg.inv(M);ww=M@W;rad=unit(ww[a,:3,3]-c-axis*((ww[a,:3,3]-c)@axis));lat=np.cross(axis,rad);lift=axis*np.sign((ww[a,:3,3]-c)@axis)
    def paths(par):
        spin0,spin1,spin2,lat0,rad0,zd,approach,handoff=par
        eng=ease((t-a+28)/24)*ease((b+16-t)/17)
        fraction=np.clip((truth-truth[a])/max(.02,abs(truth[b-1]-truth[a])),-1,1)
        hold=ease((t-a+5)/max(8,handoff))
        phase=(spin0*(1-hold)+spin1*hold+spin2*fraction)*eng
        pos=eng[:,None]*(lat*lat0+rad*rad0)+lift*(zd*eng+approach*ease((t-a+36)/14)*(1-ease((t-a+12)/12)))[:,None]
        Q=R.from_rotvec(axis*phase[:,None]).as_matrix();return pos,Q
    def transform(par,points,stop):
        pos,Q=paths(par);return (points[:stop]-c)@Q[:stop].transpose(0,2,1)+c+pos[:stop,None]
    def cost(par,stop,mu=.65):
        hist,h,_=sim(transform(par,pts,stop),mu);diff=np.rad2deg(hist-truth[:stop]);pre=abs(diff[:a+1]).max();rmse=np.sqrt(np.mean(diff**2));term=abs(diff[-1]);moving=abs(np.diff(truth[:stop]))>.002
        contact=h[moving].mean() if moving.any() else 1.
        return .8*rmse+.6*term+3*pre+14*max(0,pre-2.2)+5*max(0,term-5)+40*max(0,.96-contact)
    lo=np.array([-.50,-.22,-.28,-.004,-.004,-.0035,-.012,9]);hi=np.array([.50,.22,.28,.004,.004,.0035,.070,29]);zero=np.r_[np.zeros(7),18.]
    limits=(lo,hi);hist=[];seeds=[zero];rng=np.random.default_rng(973);cur=zero
    for epoch in range(3):
        draws=qmc.Sobol(8,scramble=True,seed=813+epoch).random_base2(8)
        if epoch==0:cases=lo+draws*(hi-lo)
        else:cases=np.array([np.clip(seeds[i%len(seeds)]+(r-.5)*(hi-lo)*(.40 if epoch==1 else .16),lo,hi) for i,r in enumerate(draws)])
        quick=sorted([(cost(p,min(n,a+4)),i) for i,p in enumerate(cases)])
        full=[]
        for _,i in quick[:40]:
            p=cases[i];v0=cost(p,n);full.append((v0,p));hist.append((v0,p))
        seeds=[p for val,p in sorted(hist,key=lambda h:h[0])[:8]];print(k,'epoch',epoch,'score',min(v for v,p in hist),flush=True)
    sk=skins[s];target=target_for(Geometry(run,dict(specs[k]['input'],key=k)),e,z);best=None
    for score,par in sorted(hist,key=lambda h:h[0])[:100]:
        off,Q=paths(par);goal=ww.copy();goal[:,:3,:3]=Q@ww[:,:3,:3];goal[:,:3,3]=(Q@(ww[:,:3,3]-c)[:,:,None])[:,:,0]+c+off
        y=x.copy();realize(y,G,s,mat@goal);gg=fk(y,prior['parents'],z['world_transform']);dept=0.;miss=0
        for t0 in np.unique(np.r_[a,np.linspace(a,b-1,19,dtype=int),b-1]):
            sc,inv=target(t0);p=sk.points(gg[t0]);opp,_,_=contact(p,sk,sc,inv,'opposition')
            if not opp or crossings(p,sk,gg[t0],s):miss+=1
            ds=sc.compute_signed_distance(tensor(p*.001@inv[:3,:3].T+inv[:3,3]),nthreads=1,nsamples=3).numpy();dept=max(dept,-ds.min()*1000)
        v0=score+miss*180+35*max(0,dept-2.5)
        if best is None or best[0]>v0:best=(v0,par,y,miss,dept)
    val,par,y,miss,depth=best;out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y))
    (out/'config.json').write_text(json.dumps(dict(key=k,parent=v,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),integrator_source=sha(HERE/'knob_rollout.cc'),equivalence_rad=err,parameters=par.tolist(),score=val,sampled_missed=miss,sampled_penetration_mm=depth)))
    evaluate(k,V);assess((V,k));q=summarize(k,V);print(k,q['geometry_reasons'],measure(k,V,model)['trials']['1000-0.65-hand1'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(safe,['rotate_the_right_hearth_right_arm_clockwise','rotate_the_right_hearth_left_arm_counterclockwise']))
