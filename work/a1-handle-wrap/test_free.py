from pathlib import Path
import sys,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'a1-basic-review/quality'))
from dynamic_passive import simulate
p=Path(sys.argv[1]);z=dict(np.load(p/'probe.npz'));out={}
for n in [75,len(z['T'])]:
    config=dict(z,e=n)
    out[str(n)]=dict(hand=simulate(config,mu=.6,stage='hold'),no_hand=simulate(config,mu=.6,stage='hold',variant='absent'))
(p/'free.json').write_text(json.dumps(out,indent=2))
