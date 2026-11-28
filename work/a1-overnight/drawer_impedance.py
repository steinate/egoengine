"""Infer a smooth palm advance from drawer inertia and remeasure the unpowered slider independently."""
from drawer_free import *
from lock import realize,ease
from appliance import audit
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from grade import limits
from scipy.spatial.transform import Rotation as R
V='overnight_drawer_impedance'
def solve(k):
    e,Q,field,truth,_=rig(k);a,b=e['start'],e['end_exclusive'];N=len(truth);s=e['side'][0].upper();sk=skins[s];idx=[pad[np.linspace(0,len(pad)-1,48,dtype=int)] for pad in sk.tip];w=names.index(s+'_Hand');fr=np.arange(N)
    vels=np.gradient(truth,1/30);acc=np.gradient(vels,1/30);scores=[]
    for src in (HERE/'drawer_free').glob('*/'+k+'.json'):
        parent=src.parent.name
        if parent in ('overnight_drawer_press',V):continue
        path=worker_path(k,parent);z=dict(np.load(path));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);pt=np.stack([sk.points(g)[idx]*.001@Q for g in G]);height=field(pt[...,:2]);depth=pt[...,2]-height-truth[:,None,None];valid=np.isfinite(depth);depth=np.nan_to_num(depth,nan=-.5)
        # Solve a small least-compressive fingertip offset at each recorded frame.
        for gain,ret,lead in [(1.,.012,0),(1.25,.017,1),(.78,.01,0),(1.05,.02,2)]:
            desired=np.clip((.9+5.5*vels+.6*acc)*gain,0,6.);desired[:a]=0;desired[b:]=0;desired[-1]=0
            ds=np.zeros(N)
            for f in range(N):
                t=min(N-1,f+lead);tar=desired[t]
                band=depth[f][valid[f]]
                if not len(band):continue
                if f<a or f>=b:
                    ds[f]=min(0.,-max(band)-ret);continue
                low=-max(band)-.005;high=low+.022
                for step in range(13):
                    u=(low+high)/2;compression=np.where(valid[f],np.maximum(0.,depth[f]+u+.0012),0.)
                    cf=np.minimum(3.,285*compression.sum(1)).sum()
                    if cf<tar:low=u
                    else:high=u
                ds[f]=(low+high)*.5
            ds=np.clip(ds,-.07,.04);mix=ease((fr-a+30)/30)*ease((b+27-fr)/28);shift=gaussian_filter1d(ds,1.05)*mix
            goal=G[:,w].copy();goal[:,:3,3]+=Q[:,2]*shift[:,None];xx=x.copy();realize(xx,G,s,goal)
            use=abs(shift)<1e-8;xx[use]=x[use]
            gg=fk(xx,prior['parents'],z['world_transform']);pts=np.stack([sk.points(g)[idx]*.001@Q for g in gg]);r=pressure(pts,field,truth,a,b,.9,True)
            ids=[names.index(s+'_'+bone) for bone in ('Upperarm','Forearm','Hand')];R0=prior['rest'][ids,:3,:3].transpose(0,2,1)
            ang=np.rad2deg(R.from_matrix((R0@xx[:,ids,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(N,3);excess=float(np.maximum(0,ang-[limits(names[i])[0] for i in ids]).max())
            # The final choice prefers physical transfer, multiple visible pads and native limits.
            cost=r['rmse_mm']+abs(r['final_mm']-r['reference_mm'])*.7+r['precontact_excursion_mm']+22*(1-r['contact_fraction'])+10*(1-r['frames_two_front_pads']/(b-a))+2*excess
            scores.append((cost,parent,xx,z,dict(root_offset_m=[0,0,0],gain=gain,retract_m=ret,lead_frames=lead,wrist_offset_m=shift.round(8).tolist(),nominal=r,joint_over_deg=excess)))
    if not scores:return
    _,parent,xx,z,cfg=min(scores,key=lambda s:s[0]);out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=xx))
    (out/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(worker_path(k,parent)),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),fit=cfg)))
    evaluate(k,V);assess((V,k));audit(k,V);measure(k,V);print(k,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.drawer-impedance-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,[k for k in plan if k.startswith('push_the_storagefurniture') and plan[k]['variant']!='registered_drawer']))
