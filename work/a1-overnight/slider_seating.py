"""Optimize smooth front-panel pressure with two independent friction settings, then repeat the actual native IK."""
from drawer_asset_fit import K,bind
from drawer_free import *
from drawer_exterior import front_depth
from lock import realize,ease
from scipy.stats import qmc
from scipy.interpolate import CubicSpline
import appliance,ctypes
V='overnight_slider_seating';ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');fn=ctypes.CDLL(str(HERE/'slider_rollout.so')).slide;fn.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ptr,ptr]
def solve(k):
    ov=bind() if k==K else {};e,Q,field,truth,drift=rig(k);a,b=e['start'],e['end_exclusive'];n=len(truth);fr=np.arange(n);s=e['side'][0].upper();sk=skins[s];wr=names.index(s+'_Hand');idx=[pad[np.linspace(0,len(pad)-1,48,dtype=int)] for pad in sk.tip];mov=abs(np.diff(truth))>.00015
    def metric(base,shift,mu):
        h=np.zeros(n);hit=np.zeros(n-1);fn(base,np.ascontiguousarray(shift),n,5,48,mu,h,hit);er=(h-truth)*1000
        return np.array([np.sqrt((er**2).mean()),abs(er[-1]),abs(er[:a+1]).max(),hit[mov].mean()])
    def loss(R):
        rms,final,pre,cov=R
        return .9*rms+.65*final+1.25*pre+38*(1-cov)+45*max(0,.91-cov)+6*max(0,pre-2.6)
    ranked=[]
    for f in (HERE/'drawer_free').glob('*/'+k+'.json'):
        v=f.parent.name
        if v==V or (k==K and v!='overnight_matched_panel'):continue
        q=read(f)['trials']['0.9-1'];score=summarize(k,v);ranked.append((len(score['geometry_reasons'])*28+abs(q['final_mm']-q['reference_mm'])+q['rmse_mm']+18*(1-q['frames_two_front_pads']/q['window_frames']),v))
    options=[];zeros=np.zeros(n);kn=np.unique(np.clip(np.r_[0,a-25,a-10,a,np.linspace(a,b-1,7),b+10,n-1].astype(int),0,n-1));basis=CubicSpline(kn,np.eye(len(kn)),axis=0,bc_type='clamped')(fr)[:,1:-1]*ease((fr-a+33)/22)[:,None]*ease((b+25-fr)/26)[:,None]
    for ge,parent in sorted(ranked)[:2]:
        src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);W=G[:,wr];pp=np.stack([sk.points(g)[idx]*.001@Q for g in G]);base=np.ascontiguousarray(pp[...,2]-field(pp[...,:2]));reference=pressure(pp,field,truth,a,b,.9,True);res=metric(base,zeros,.9);assert abs(res[0]-reference['rmse_mm'])<.015 and abs(res[3]-reference['contact_fraction'])<.005
        samples=qmc.Sobol(basis.shape[1],scramble=True,seed=782).random_base2(8)*2-1;elite=[np.zeros(basis.shape[1])];found=[]
        for scale in [.0025,.0013,.00067,.00035]:
            pool=[]
            for it,p in enumerate(samples):
                pos=elite[it%len(elite)]+scale*p;shift=basis@pos;nom=metric(base,shift,.9);weak=metric(base,shift,.5);val=loss(nom)+.46*loss(weak)+420*np.linalg.norm(np.diff(shift,n=2))+150*abs(shift).max();pool.append((val,pos))
            found.extend(pool);elite=[x[1] for x in sorted(found,key=lambda a:a[0])[:6]]
        for idx0,(value,par) in enumerate(sorted(found,key=lambda a:a[0])[:18]):
            shift=basis@par;goal=W.copy();goal[:,:3,3]+=Q[:,2]*shift[:,None];y=x.copy();realize(y,G,s,goal);gg=fk(y,prior['parents'],z['world_transform']);pp=np.stack([sk.points(g)[idx]*.001@Q for g in gg]);dep=np.ascontiguousarray(pp[...,2]-field(pp[...,:2]));r1=metric(dep,zeros,.9);r2=metric(dep,zeros,.5);options.append((loss(r1)+.46*loss(r2)+.15*ge,parent,z,y,shift,par,r1,r2))
    _,parent,z,y,h,par,r1,r2=min(options,key=lambda item:item[0]);out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));(out/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(worker_path(k,parent)),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),contact_solver_sha=sha(HERE/'slider_rollout.cc'),scene_override=ov,knots=kn.tolist(),parameters_m=par.tolist(),palm_advance_m=h.tolist())))
    evaluate(k,V);assess((V,k));appliance.audit(k,V);measure(k,V);print(k,parent,r1,r2,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as ex:list(ex.map(safe,[k for k in plan if k.startswith('push_the_storagefurniture') and plan[k]['variant']!='registered_drawer']))
