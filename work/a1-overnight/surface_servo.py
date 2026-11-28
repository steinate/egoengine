"""Track a recorded one-axis mechanism with force from the native distal pads and an independently checked forward rollout."""
from hinge_faces import *
from drawer_asset_fit import bind,K
import drawer_free,door_pressure
from scipy.ndimage import median_filter
V='overnight_surface_servo'
def feedback(base,lever,truth,a,b,floor,friction,mass,damping,scale,gain,layer,cap):
    # Approximate the continuous contact model in the co-moving surface frame; full forward simulation qualifies the result.
    h=truth[0];v=0.;cmd=np.zeros(len(base));dt=1./30
    speed=gaussian_filter1d(np.gradient(truth,dt),1.1);acc=gaussian_filter1d(np.gradient(speed,dt),1.3)
    valid=np.isfinite(base)&(lever>0.)
    raw=np.where(valid,base,-1.);lever=np.where(valid,lever,0.)
    for f in range(len(base)):
        observed=raw[f]+(truth[f]-h)*lever[f]
        nearest=observed.max()
        if nearest<-.06:continue
        allow=a-5<=f<b+10
        # A small preload below the brake keeps already seated fingers in contact when speed is small.
        desire=(friction*(1 if abs(speed[f])>.0001 else .45)+damping*speed[f]+mass*acc[f]+gain*mass*(speed[f]-v)+gain*gain*.25*mass*(truth[f]-h))
        desire=max(floor*friction,min(cap,float(desire))) if allow else 0.
        lo=-nearest-.0012-.003;hi=lo+.011
        for _ in range(15):
            u=(lo+hi)*.5;F=scale*np.maximum(0,observed+u+layer);total=F.sum(1);F*=np.minimum(1,cap/np.maximum(total,1e-12))[:,None]
            if (F*lever[f]).sum()<desire:lo=u
            else:hi=u
        cmd[f]=np.clip((lo+hi)*.5,-.034,.034)
        for _ in range(6):
            gap=raw[f]+(truth[f]-h)*lever[f]+cmd[f];F=np.where((gap>-layer)&(gap<.008),np.maximum(0,gap+layer),0.)*scale;F*=np.minimum(1,cap/np.maximum(F.sum(1),1e-12))[:,None]
            tau=(F*lever[f]).sum();v+=(tau-damping*v)*(dt/6)/mass;v=max(0.,v-friction*(dt/6)/mass);h+=v*dt/6
    return cmd
def solve(k):
    slide=k.startswith('push_');override=bind() if k==K else {}
    if slide:
        e,Q,field,truth,_=drawer_free.rig(k);T=np.tile(np.eye(4),(len(truth),1,1));T[:,:3,:3]=Q;T[:,:3,3]=Q[:,2]*truth[:,None]
    else:
        e,truth,S,c,Q,sur,width,_=geometry(k);J=np.tile(np.eye(4),(len(truth),1,1));J[:,:3,:3]=Q@R.from_rotvec(np.c_[truth*0,truth*0,truth]).as_matrix();J[:,:3,3]=c;T=np.linalg.solve(S,J)
    a,b=e['start'],e['end_exclusive'];n=len(truth);fr=np.arange(n);s=e['side'][0].upper();w=names.index(s+'_Hand');sk=skins[s];idx=[pad[np.linspace(0,len(pad)-1,48 if slide else 36,dtype=int)] for pad in sk.tip]
    direction=T[:,:3,2 if slide else 1];testdir=HERE/('drawer_free' if slide else 'door_pressure');seeds=[]
    for path in testdir.glob('*/'+k+'.json'):
        parent=path.parent.name
        if k==K and parent not in ('overnight_matched_panel','overnight_slider_seating'):continue
        if parent==V or not worker_path(k,parent).is_file():continue
        q=read(path)['trials']['0.9-1' if slide else '0.35-1'];summ=summarize(k,parent)
        if slide and q['frames_two_front_pads']<.77*q['window_frames']:continue
        issues=summ['geometry_reasons'];pen=max([0]+[t['peak_mm'] for t in (summ['gate'] or {}).get('events',[])])
        loss=18*len(issues)+.4*min(pen,30)+12*(1-q['contact_fraction'])+q.get('rmse_mm',q.get('rmse_deg'))*.3
        seeds.append((loss,parent))
    if not seeds:return
    best=None;ds=np.unique(np.array(sorted(set([0,a,b-1,n-1]+list(range(0,n,10))))))
    for old,parent in sorted(seeds)[:4]:
        src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);W=G[:,w]
        from hinge_impedance import fast
        from slider_seating import fn
        def state(gg):
            P=np.stack([sk.points(g)[idx]*.001 for g in gg]);P=(P-T[:,None,None,:3,3])@T[:,None,:3,:3]
            if slide:return np.ascontiguousarray(P[...,2]-field(P[...,:2])),np.ones_like(P[...,2])
            return P[...,1]-sur[0](P[...,::2]),np.maximum(0.,P[...,0])
        if not slide:
            fields=[np.ascontiguousarray(p.values,dtype=float) for p in sur];dims=fields[0].shape;lat,up=sur[0].grid;grid=np.array([lat[0],up[0],1/np.diff(lat).mean(),1/np.diff(up).mean()])
        def trial(g,st,br):
            hist=np.zeros(n);hit=np.zeros(n-1)
            if slide:fn(np.ascontiguousarray(st+truth[:,None,None]),np.zeros(n),n,5,48,br,hist,hit)
            else:
                PP=np.stack([sk.points(g0)[idx]*.001 for g0 in g]);PP=((PP@S[:,None,:3,:3].transpose(0,1,3,2)+S[:,None,None,:3,3])-c)@Q;fast(np.ascontiguousarray(PP),n,5,36,*fields,*dims,grid,width,br,.012,hist,hit,np.zeros(1))
            factor=1000 if slide else 180/np.pi;err=(hist-truth)*factor;moving=abs(np.diff(truth))>(.00015 if slide else np.deg2rad(.1));co=hit[moving].mean();pre=abs(err[:a+1]).max()
            return .5*abs(err[-1])+np.mean(err**2)**.5+pre+3*max(0,pre-(3 if slide else 2))+38*(1-co)+80*max(0,.9-co)
        base,lev=state(G);mix=ease((fr-a+21)/18)*ease((b+21-fr)/18)
        for floor,gain in [(.05,15),(.45,22),(.7,28)]:
            params=(.9,.6,5.5,285,3.) if slide else (.012,.35*width*width/3,.026,320,4.)
            mu,inertia,damp,fac,cap=params
            advance=np.zeros(n);st=base
            for it in range(3):
                incremental=feedback(st,lev,truth,a,b,floor,mu,inertia,damp,fac,gain,.0012,cap)*mix
                for sigma in [.75,1.5]:
                    shift=np.clip(advance+gaussian_filter1d(median_filter(incremental,3),sigma),-.038,.038);goal=W.copy();goal[:,:3,3]+=direction*shift[:,None];y=x.copy();realize(y,G,s,goal);gg=fk(y,prior['parents'],z['world_transform']);out,lk=state(gg);cost=trial(gg,out,.9 if slide else .35)+.24*trial(gg,out,.5 if slide else .5)+.4*old+250*np.max(abs(np.diff(shift,n=2)))
                    pads=np.sort(np.nan_to_num(abs(out),nan=.1),axis=2)[:,:,2];dual=((pads[a:b]<.003).sum(1)>=2).mean();cost+=55*max(0,.88-dual)
                    sample_peak=np.max(np.nan_to_num(out[a:b],nan=-1));cost+=900*max(0,sample_peak-.004)
                    if best is None or cost<best[0]:
                        best=(cost,parent,z,y,dict(advance_m=shift.tolist(),floor=floor,gain=gain,sigma=sigma,iteration=it,estimated_two_pads=float(dual),estimated_peak_extension_mm=float(sample_peak*1000)))
                    if sigma==.75:step=(shift,out,lk)
                advance,st,lev=step
    cost,parent,z,y,cfg=best;out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));cfg.update(parent=parent,worker_sha256=sha(out/'worker.npz'),parent_sha256=sha(worker_path(k,parent)),solver_sha256=sha(__file__),scene_override=override)
    pc=read(worker_path(k,parent).with_name('config.json'))
    if 'root_offset_m' in pc:cfg['root_offset_m']=pc['root_offset_m']
    (out/'config.json').write_text(json.dumps(cfg));evaluate(k,V);assess((V,k));appliance.audit(k,V)
    if slide:drawer_free.measure(k,V)
    else:appliance_witness.check(k,V);print(door_pressure.measure(k,V),flush=True)
    print(k,parent,cost,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    keys=[k for k in plan if (k.startswith('push_the_storagefurniture') and k!=K and plan[k]['variant']!='registered_drawer') or k in ('close_the_microwave_right_arm','close_the_microwave_right_arm_part1','close_the_microwave_left_arm_part1')]
    with ProcessPoolExecutor(6) as ex:list(ex.map(safe,keys))
