"""Seat additional fingertips anatomically while an independently simulated drawer responds to the loaded pad."""
from slider_seating import *
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

VERSION = 'overnight_slider_pad_sharing'

def solve_one(k,unloading=False):
    variant='overnight_drawer_finish' if unloading else VERSION
    e,Q,field,travel,_=rig(k)
    a,b=e['start'],e['end_exclusive']
    s=e['side'][0].upper()
    sk=skins[s]
    pad_ids=np.array([p[np.linspace(0,len(p)-1,48,dtype=int)] for p in sk.tip])
    frame=np.arange(len(travel))
    blend=ease((frame-a+14)/14)*ease((b+18-frame)/19)
    axis=Q[:,2]
    moving=abs(np.diff(travel))>.00015
    def pose(x,z):
        G=fk(x,prior['parents'],z['world_transform'])
        xyz=np.stack([sk.points(g)[pad_ids] for g in G])*.001
        scene=xyz@Q
        depth=scene[...,2]-field(scene[...,:2])
        return G,xyz,depth
    def rate(depth):
        dual=((np.isfinite(depth)&(depth>travel[:,None,None]-.003)&(depth<travel[:,None,None]+.0025)).sum(2)>=3).sum(1)
        raw=np.ascontiguousarray(depth);stats=[]
        for mu in (.9,.5):
            h=np.zeros(len(frame));hit=np.zeros(len(frame)-1)
            fn(raw,np.zeros(len(frame)),len(frame),5,48,mu,h,hit)
            err=abs(h-travel)*1000
            stats.append([float(err[-1]),float(np.sqrt(np.mean(err**2))),float(err[:a+1].max()),float(hit[moving].mean())])
        cost=0.
        for w,(end,rms,pre,cov) in zip((1.,.27),stats):
            cost+=w*(.6*end+rms+2*pre+7*max(0,pre-3)+60*max(0,.90-cov)+35*(1-cov))
        pct=(dual[a:b]>=2).mean()
        return cost+160*(1-pct),int((dual[a:b]>=2).sum()),stats
    best=None
    for parent in (('overnight_drawer_unload',) if unloading else ('overnight_surface_servo','overnight_slider_seating','overnight_matched_panel')):
        src=worker_path(k,parent)
        if not src.exists():continue
        z=dict(np.load(src));x=z['local'];gd,_,raw=pose(x,z)
        signed=raw-travel[:,None,None];nearest=np.sort(np.nan_to_num(signed,nan=-1.),axis=2)[:,:,-3]
        eligible=np.argsort(-np.median(nearest[a:b],axis=0))
        if unloading:eligible=np.argsort(-np.median(nearest[b-6:b],axis=0))
        for digits in ([eligible[:1],eligible[1:2],eligible[:2],eligible[1:3],eligible[2:4]] if unloading else [eligible[:3],eligible[:4],eligible[1:4]]):
            for target in ((-.00265,-.00215,-.00160) if unloading else (-.00225,-.00155,-.00085)):
                y=x.copy()
                for iteration in range(12 if unloading else 7):
                    G,xyz,depth=pose(y,z);sep=depth-travel[:,None,None]
                    if iteration:
                        cost,n,stats=rate(depth)
                        travel_error=np.max(np.abs(y[:, :, :3,:3]-x[:,:,:3,:3]),axis=(0,1)).max()
                        cost+=1.2*travel_error
                        if unloading:
                            tg=target_for(Geometry(run,dict(specs[k]['input'],key=k)),e,z)
                            missing=sum(contact(sk.points(G[f]),sk,*tg(f),'push')[1]<1 for f in range(b-12,b))
                            bad=any(crossings(sk.points(G[f]),sk,G[f],s) for f in range(b-12,b))
                            end,rms,pre,cov=stats[0]
                            cost+=400*(int(end>=9.98)+int(cov<.88)+int(pre>=3.97)+int(rms>=7.98)+int(bad))+95*missing
                        if best is None or cost<best[0]:
                            best=cost,parent,y.copy(),z,dict(digits=[str(DIGITS[d]) for d in digits],target_mm=target*1000,iterations=iteration,two_pad_frames=n,frames=b-a,rollouts=stats)
                    for d in digits:
                        joint=names.index(s+'_'+DIGITS[d]+'1')
                        sd=np.nan_to_num(sep[:,d],nan=-1.)
                        ids=np.argsort(sd,axis=1)[:,-3]
                        near=sd[frame,ids];lever=xyz[frame,d,ids]-G[:,joint,:3,3]
                        jac=np.cross(lever,axis)
                        # A force-bearing digit can keep its preload. Other pad patches close an exterior gap only.
                        gap=np.clip(target-near,0,.015);gap[(near<-.04)|(frame<a-16)|(frame>b+19)]=0.
                        step=jac*(gap/(np.sum(jac*jac,axis=1)+.00008))[:,None]
                        if unloading:step*= (ease((frame-b+15)/7)*(1-ease((frame-b)/8)))[:,None]
                        step=gaussian_filter1d(step*blend[:,None],1.1 if unloading else 2,axis=0)*.62
                        step*=np.minimum(1.,.065/np.maximum(np.linalg.norm(step,axis=1),1e-8))[:,None]
                        par=G[:,prior['parents'][joint],:3,:3]
                        y[:,joint,:3,:3]=par.transpose(0,2,1)@Rotation.from_rotvec(step).as_matrix()@par@y[:,joint,:3,:3]
    if best is None:return
    cost,parent,y,z,rec=best
    p=folder/variant/k;p.mkdir(parents=True,exist_ok=True);np.savez_compressed(p/'worker.npz',**dict(z,local=y))
    c=read(worker_path(k,parent).with_name('config.json'));c={j:c[j] for j in ('root_offset_m','scene_override') if j in c}
    c.update(finger_pad_seating=rec,parent=parent,parent_sha256=sha(worker_path(k,parent)),solver_sha256=sha(__file__),worker_sha256=sha(p/'worker.npz'))
    (p/'config.json').write_text(json.dumps(c));evaluate(k,variant);assess((variant,k));appliance.audit(k,variant);measure(k,variant)
    print(k,rec,summarize(k,variant)['geometry_reasons'],flush=True)
    if unloading and not summarize(k,variant)['geometry_reasons'] and read(HERE/'drawer_free'/variant/(k+'.json'))['trials']['0.9-1']['passed']:
        from render_queue import render
        render(k,variant)
def task(k):
    try:solve_one(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    keys=[k for k,p in plan.items() if k.startswith('push_the_storagefurniture') and k!=K and p['variant']!='registered_drawer' and not p['freeze']]
    with ProcessPoolExecutor(4) as pool:list(pool.map(task,keys))
