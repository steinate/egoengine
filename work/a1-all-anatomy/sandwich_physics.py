"""Test the rendered trajectories using 15 compliant distal sites and two free rigid slices."""
from sandwich_pinch import *
import multiprocessing as mp
sys.path.insert(0,str(here.parent/'a1-slice-pinch'))
from pad_probe import measure
prior=dict(rig)
def run(t):
    s,force=t;ev=next(e.copy() for e in recipe if e['side']==s);j=next(i for i,e in enumerate(row['events']) if e['side']==s)
    f=ev['contact_frame'];zz=np.load(out/'worker.npz');sk=skins[s];T=fields[j].T[f];vv=(sk.points(fk(zz['local'][f:f+1],parents,world)[0])-T[:3,3]*1000)@T[:3,:3]
    ev['distal_targets_mm']=vv[np.load(out/(s+'.npz'))['indices']].reshape(5,6,3).mean(1).tolist()
    d=A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/ev['object']
    try:r=measure(zz,d,ev,prior,s,max(force,0),enable=force>=0,feedback=force>0,whole_hold=True)
    except RuntimeError as exc:r={'passed':False,'error':str(exc)}
    return s,force,r
if __name__=='__main__':
    result={}
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        for s,f,r in pool.map(run,[(s,f) for s in 'LR' for f in [-1,0,3.5,4.5,6.]]):
            print(s,f,r,flush=True);result.setdefault(s,{})[str(f)]=r
    (out/'load-full.json').write_text(json.dumps(dict(worker_sha256=hashlib.sha256((out/'worker.npz').read_bytes()).hexdigest(),mode='15 compliant distal pads, friction 0.65, wrist-relative slip feedback, object free after preloading',assumed_mass_kg={'R':.025,'L':.035},trials=result)))
