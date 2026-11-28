"""Track a passive drawer by choosing a smooth, bounded normal displacement of a geometry-checked pushing hand."""
from slider_seating import *
from scipy.ndimage import gaussian_filter1d
VERSION='overnight_beam_push'
def pressure_lookup(p1,p2,mu,offsets):
    grid=np.linspace(-.09,.09,1801);rows=[]
    for step in range(1,17):
        pp=p1+(p2-p1)*(step/16.);ys=np.zeros(len(grid))
        for finger in pp:
            ds=np.sort(finger[np.isfinite(finger)]);sums=np.r_[0.,np.cumsum(ds)]
            lo=np.searchsorted(ds,-.0012-grid);hi=np.searchsorted(ds,.009-grid)
            ys+=np.minimum(3.,285*(sums[hi]-sums[lo]+(hi-lo)*(.0012+grid)))
        rows.append(ys)
    return grid,np.asarray(rows)
def beam(base,truth,a,b,limit=4.5,wide=False):
    n=len(truth);dt=1/30/16.;options=np.arange(-limit,limit+.02,.24)*.001;options=np.unique(np.r_[options,0.]);P=len(options);time=np.arange(n)
    movers=abs(np.diff(truth))>.00015
    dcs=base-truth[:,None,None]
    contact=np.empty((n,P))
    for f in time:
        gap=dcs[f][None,:,:]+options[:,None,None];contact[f]=((np.isfinite(gap)&(gap>-.003)&(gap<.0025)).sum(2)>=3).sum(1)
    x=np.zeros(1);v=np.zeros(1);prev=np.zeros(1);last=np.zeros(1);cost=np.zeros(1);hist=np.zeros((1,1))
    for f in range(1,n):
        if f<a-25 or f>b+20:opts=np.array([0.]);num=np.array([np.where(options==0)[0][0]])
        else:opts=options;num=np.arange(P)
        prev0,adv=np.broadcast_arrays(prev[:,None],opts[None]);old=prev0.ravel();adv=adv.ravel();kcount=len(opts)
        pos=np.repeat(x,kcount);vel=np.repeat(v,kcount);hits=np.zeros(len(pos),bool);force_peak=np.zeros(len(pos));pre=max(0.,float(f<a-1))
        grid,tab=pressure_lookup(dcs[f-1],dcs[f],.9,opts)
        for i in range(1,17):
            u=i/16.;val=old*(1-u)+adv*u+truth[f-1]*(1-u)+truth[f]*u-pos
            forces=np.interp(val,grid,tab[i-1],left=0,right=0);hits|=forces>.05;force_peak=np.maximum(force_peak,forces)
            vel=np.maximum(0.,vel+(forces-5.5*vel-.9)*dt/.6);pos+=vel*dt
        err=1000*(pos-truth[f]);rate=np.gradient(truth)[f]*30
        pathcost=np.repeat(cost,kcount)+(.20 if f<b else 1.3)*err**2+.095*(np.minimum(60,np.abs(vel-rate)*1000))**2
        if movers[f-1]:pathcost+=125*~hits
        if a<=f<b:pathcost+=np.tile(np.maximum(0,2-contact[f,num])**2,len(x))*190
        if pre:pathcost+=8*err**2+25*np.maximum(0,abs(err)-2.)**2
        # Finger and palm movement between frames is continuous in the substep rollout.
        pathcost+=4.0*((adv-old)*1000)**2+5.5*((adv-2*old+np.repeat(last,kcount))*1000)**2+.34*(adv*1000)**2+1.5*np.maximum(0,force_peak-8)**2
        # Preserve different drawer positions/speeds and finger setpoints, so the best path can change later.
        key=np.stack((np.rint(err/.55),np.rint(vel/.012),np.rint(adv/.0007)),1)
        order=np.argsort(pathcost);_,ix=np.unique(key[order],axis=0,return_index=True)
        keep=order[np.sort(ix)[:(85 if wide else 45)]];parent=keep//kcount
        x=pos[keep];v=vel[keep];cost=pathcost[keep];last=prev[parent];prev=adv[keep];hist=np.c_[hist[parent],prev]
    return hist[np.argmin(cost)],float(cost.min())
def solve_task(k):
    srcv='overnight_matched_panel';src=worker_path(k,srcv)
    if not src.is_file():return
    e,Q,field,truth,drift=rig(k);a=e['start'];b=e['end_exclusive'];s=e['side'][0].upper();w=names.index(s+'_Hand');z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);W=G[:,w];sk=skins[s];ids=np.stack([q[np.linspace(0,len(q)-1,48,dtype=int)] for q in sk.tip]);fr=np.arange(len(x))
    def state(Y):
        g=fk(Y,prior['parents'],z['world_transform']);P=np.stack([sk.points(t)[ids] for t in g])*.001@Q;return P,P[...,2]-field(P[...,:2])
    P,base=state(x);best=None;goal=W.copy()
    for limit in [2.6,4.8,7.]:
        shift,bcost=beam(base,truth,a,b,limit,wide=limit==4.8)
        for sigma in (0.,.6,1.1):
            corr=gaussian_filter1d(shift,sigma) if sigma else shift;goal[:,:3,3]=W[:,:3,3]+corr[:,None]*Q[:,2]
            y=x.copy();realize(y,G,s,goal);P1,base1=state(y);nom=pressure(P1,field,truth,a,b,.9,True);weak=pressure(P1,field,truth,a,b,.5,True)
            ge=Geometry(run,dict(specs[k]['input'],key=k));tar=target_for(ge,e,z);deep=0;missing=0;g=fk(y,prior['parents'],z['world_transform'])
            for f in np.unique(np.r_[np.linspace(max(0,a-20),min(b+6,len(x)-1),39,dtype=int),a,b-1]):
                sc,M=tar(f);p=sk.points(g[f]);local=p*.001@M[:3,:3].T+M[:3,3];deep=max(deep,-sc.compute_signed_distance(tensor(local),nthreads=1,nsamples=3).numpy().min()*1000)
                if a<=f<b:missing+=int(not contact(p,sk,sc,M,'push')[1])
            rank=(int(not nom['passed'])+int(deep>9)+int(nom['frames_two_front_pads']<.85*(b-a)),int(not nom['passed']),int(nom['frames_two_front_pads']<.85*(b-a)),30*missing+8*max(0,deep-3)+1.7*nom['rmse_mm']+abs(nom['final_mm']-nom['reference_mm'])+.5*(b-a-nom['frames_two_front_pads'])+.4*weak['rmse_mm']+100*np.abs(np.diff(corr,n=2)).max())
            if best is None or rank<best[0]:best=rank,y,dict(nominal=nom,weak=weak,limit_mm=limit,sigma=sigma,advance_m=corr.tolist(),peak_sample_mm=float(deep),missing_samples=missing,beam_cost=bcost)
        if best[0][0]==0:break
    _,y,recipe=best;dest=folder/VERSION/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=y));orig=read(src.with_name('config.json'));source={t:orig[t] for t in ('scene_override','root_offset_m') if t in orig}
    (dest/'config.json').write_text(json.dumps(dict(**source,parent=srcv,parent_sha=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha=sha(__file__),inverse_pressure=recipe)))
    evaluate(k,VERSION);assess((VERSION,k));measure(k,VERSION);appliance.audit(k,VERSION);print('beam',k,recipe['nominal'],summarize(k,VERSION)['geometry_reasons'],flush=True)
def safe(k):
    try:solve_task(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    tasks=[k for k,r in plan.items() if k.startswith('push_the_storagefurniture') and not r['freeze'] and k!=K and r['variant']!='registered_drawer']
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,tasks))
