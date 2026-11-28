"""Keep the pinches that transported the free object under the predeclared load test."""
import json
from pathlib import Path
import numpy as np
here=Path.home()/'Documents/Codex/artifacts/a1-slice-pinch'
for obj in ['cheese_0','bread_0']:
    passed=[];events=[]
    for report in sorted(here.glob('rank-*.json')):
        for r in json.loads(report.read_text()):
            if r['object']==obj and r['passed']:
                lab=r['set'];src=np.load(here/lab/obj/'candidates.npz')
                c=r['c'];passed.append({n:src[n][c] for n in ['wrist_R','wrist_mm','finger_R','score','goals','signs','params']});passed[-1]['params']=np.pad(passed[-1]['params'],(0,4-len(passed[-1]['params'])))
                events.append(r)
    assert len(passed);out=here/'loaded'/obj;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'candidates.npz',**{n:np.array([p[n] for p in passed]) for n in passed[0]},ids=src['ids'])
    (out/'designs.json').write_text(json.dumps(events))
