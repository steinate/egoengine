"""Use the existing passive simulation and distal pad material to screen seating transients."""
import sys,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
key=sys.argv[1];sys.argv=[sys.argv[0],'--allow-root']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
sys.path.insert(0,str(root.parent/'a1-overnight'))
from registered_stove_grip import bind
import knob_skin as m
import numpy as np
bind(key);model=m.rig(key);event,truth,axis,c,radius,err,M,field=model
for path in [root/key/'approaches'/str(v) for v in [0,-4,4,-8,8]]:
    z=np.load(path/'worker.npz');G=m.fk(z['local'],m.prior['parents'],z['world_transform']);points,area,sl=m.pad_points(key,z,G,M,1000)
    results={}
    for friction in [.65,.45]:
        q,h,force=m.run_trial(points,axis,c,radius,field,friction,True,area=area,slices=sl)
        er=np.rad2deg(q-truth);start=event['start']
        res=dict(pre=float(max(abs(er[:start+1]))),end=float(abs(er[-1])),rmse=float(np.sqrt(np.mean(er**2))),contact=float(h[abs(np.diff(truth))>np.deg2rad(.12)].mean()),final=float(np.rad2deg(q[-1])),reference=float(np.rad2deg(truth[-1])))
        res['passed']=res['pre']<3 and res['end']<8 and res['rmse']<8 and res['contact']>.9
        results[str(friction)]=res
    (path/'screen.json').write_text(json.dumps(dict(trials=results,worker_sha256=hashlib.sha256((path/'worker.npz').read_bytes()).hexdigest())))
    print('TEST',key,path.name,results,flush=True)
app.close()
