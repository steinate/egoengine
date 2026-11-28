"""Retest the new hands on the project's passive hinge with the registered target geometry."""
import json
import sys
from pathlib import Path
base=Path(__file__).resolve().parent
key=sys.argv[1]
sys.argv=[sys.argv[0],'--allow-root']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
sys.path.insert(0,str(base.parent/'a1-overnight'))
from registered_stove_grip import bind
import knob_skin
bind(key)
knob_skin.worker_path=lambda k,v:base/k/'worker.npz'
res=knob_skin.measure(key,'a1_knob_anatomy',full=True)
(base/key/'passive.json').write_text(json.dumps(res,indent=2))
print('PASSIVE',key,res['trials']['1000-0.65-hand1'],flush=True)
app.close()
