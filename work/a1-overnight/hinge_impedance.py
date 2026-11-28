"""Refine hand compression and timing against the measured closed-loop passive door trajectory."""
from door_pressure import *
from appliance import audit
from appliance_witness import check
from lock import realize,ease
from scipy.stats import qmc
import ctypes
V='overnight_hinge_impedance'
ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
fast=ctypes.CDLL(str(HERE/'hinge_rollout.so')).hinge
fast.argtypes=[ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr,ptr,ctypes.c_int,ctypes.c_int,ptr,ctypes.c_double,ctypes.c_double,ctypes.c_double,ptr,ptr,ptr]
def solve(k):
    e,truth,S,c,Q,sur,w,err=geometry(k);s=e['side'][0].upper();a,b=e['start'],e['end_exclusive'];n=len(truth);fr=np.arange(n);sk=skins[s];wr=names.index(s+'_Hand');idx=np.stack([pad[np.linspace(0,len(pad)-1,36,dtype=int)] for pad in sk.tip]);dims=sur[0].values.shape;fields=[np.ascontiguousarray(f.values,dtype=float) for f in sur];lat,up=sur[0].grid;grid=np.array([lat[0],up[0],1/np.diff(lat).mean(),1/np.diff(up).mean()])
    def trial(P,mass):
        hist=np.zeros(n);hits=np.zeros(n-1);peak=np.zeros(1);fast(np.ascontiguousarray(P,dtype=float),n,5,36,*fields,*dims,grid,w,mass,.012,hist,hits,peak);v=abs(np.diff(truth))>np.deg2rad(.1);de=np.rad2deg(hist-truth);cov=hits[v].mean();pre=abs(de[:a+1]).max();rms=np.mean(de**2)**.5;final=abs(de[-1]);return np.array([pre,rms,final,cov])
    def score(y):
        pre,rms,final,cov=y;return 2*pre+2*rms+final+30*(1-cov)+45*max(0,.89-cov)+10*max(0,pre-2.5)+3*max(0,final-6)
    opts=[]
    for parent in ['overnight_door_surface_slide','overnight_hinge_elbow','overnight_free_reach','overnight_polish',plan[k]['variant']]:
        if not worker_path(k,parent).is_file():continue
        q=summarize(k,parent);flags=q['geometry_reasons'];inside=max([e['peak_mm'] for e in (q['gate'] or {}).get('events',[])]+[0]);margin=.8*min(40,inside)+55*len(flags)+.32*max(q['world_accel_p99'].values())
        opts.append((margin,parent))
    options=[]
    for margin,parent in sorted(opts)[:2]:
        src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr];X=np.stack([sk.points(v)[idx]*.001 for v in g]);P=((X@S[:,None,:3,:3].transpose(0,1,3,2)+S[:,None,None,:3,3])-c)@Q;rot=np.stack([-np.sin(truth),np.cos(truth),np.zeros(n)],1);dW=rot@Q.T;dW=(np.linalg.inv(S)[:,:3,:3]@dW[:,:,None])[:,:,0];raw=trial(P,.35)
        ref=simulate(P,sur,truth,a,b,w,.35,.012,True)
        assert abs(raw[1]-ref['rmse_deg'])<.025 and abs(raw[3]-ref['contact_fraction'])<.008,(k,raw,ref)
        curves=np.stack([ease((fr-a+20)/20)*ease((b+18-fr)/19),ease((fr-a+24)/15)*ease((a+7-fr)/12),ease((fr-a+3)/12)*ease(((a+b)*.5+8-fr)/18),ease((fr-(a+b)*.5+8)/15)*ease((b+5-fr)/12)],axis=1)
        draws=qmc.Sobol(4,scramble=True,seed=925).random_base2(7)*2-1
        trials=[]
        for zz in np.vstack([np.zeros(4),draws*np.array([.0025,.005,.0016,.0016])]):
            curve=curves@zz;P1=P+rot[:,None,None,:]*curve[:,None,None,None];pred=trial(P1,.35)
            value=score(pred)+margin+80*np.abs(zz).max()
            if len(trials)>=10 and value>max(p[0] for p in trials):continue
            trials.append((value,zz,curve));trials=sorted(trials,key=lambda t:t[0])[:10]
        for fitted,params,curve in trials:
            goal=W.copy();goal[:,:3,3]+=dW*curve[:,None];xx=x.copy();realize(xx,g,s,goal);gg=fk(xx,prior['parents'],z['world_transform']);Y=np.stack([sk.points(v)[idx]*.001 for v in gg]);PP=((Y@S[:,None,:3,:3].transpose(0,1,3,2)+S[:,None,None,:3,3])-c)@Q;res=trial(PP,.35);light=trial(PP,.25);heavy=trial(PP,.5);cost=score(res)+.22*(score(light)+score(heavy))+margin;options.append((cost,parent,z,xx,params,curve,res))
    score0,parent,z,x,par,curve,res=min(options,key=lambda x:x[0]);out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(worker_path(k,parent)),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),integrator_sha256=sha(HERE/'hinge_rollout.cc'),seating_params_m=par.tolist(),displacement_m=curve.tolist(),phase_score=res.tolist())))
    evaluate(k,V);assess((V,k));audit(k,V);check(k,V);result=measure(k,V);print(k,parent,summarize(k,V)['geometry_reasons'],result,flush=True)
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,['close_the_microwave_right_arm_part1','close_the_microwave_left_arm','close_the_microwave_right_arm','close_the_microwave_left_arm_part1']))
