"""Actuate the hand only, with a matched no-hand control at the same start pose."""
from pathlib import Path
import sys,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'a1-basic-review/quality'))
from dynamic_passive import simulate
for p in sys.argv[1:]:
    d=Path(p);z=dict(np.load(d/'probe.npz'));res={'worker_sha256':str(z.pop('worker_sha256')),'mass_kg':float(z['mass']),'friction':.6,'frames':int(z['e'])}
    for mode in ('after','absent'):res[mode]=simulate(z,mu=.6,stage='hold',variant=mode)
    (d/'load.json').write_text(json.dumps(res,indent=2));print(d.name,res['after'],flush=True)
