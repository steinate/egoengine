"""Export the registered hinge field and native fingertip areas used by the passive test."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'--allow-root']
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
sys.path.insert(0,str(root.parent/'a1-overnight'))
from registered_stove_grip import bind
import knob_skin as m
import numpy as np
for p in root.glob('rotate_*/worker.npz'):
    k=p.parent.name
    bind(k)
    event,truth,axis,c,radius,err,M,field=m.rig(k)
    z=np.load(p);g=m.fk(z['local'],m.prior['parents'],z['world_transform'])
    pts,area,sl=m.pad_points(k,z,g,M,1000)
    np.savez_compressed(p.with_name('field.npz'),pts=pts,area=area,digits=np.concatenate([np.full(s.stop-s.start,i) for i,s in enumerate(sl)]),grid=field.values,low=[a[0] for a in field.grid],dx=[a[1]-a[0] for a in field.grid],axis=axis,c=c,radius=radius,M=M,truth=truth)
app.close()
