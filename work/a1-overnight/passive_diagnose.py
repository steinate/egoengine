"""Separate initial support drift, hand-induced precontact drift, and loss after lift."""
from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'a1-all-grasps'))
from passive_local import module
base=Path.home()/'Documents/Codex/artifacts/a1-overnight'
def one(path):
    meta=json.loads((path.parent/'meta.json').read_text());z=dict(np.load(path));a=int(z['b']);b=int(z['e']);T=z['T']
    report=dict(worker=meta['worker_sha256'],variant=meta['variant'],key=meta['key'],start=a,end=b)
    for mode in ('actual','no_hand'):
        scene=dict(z)
        if mode=='no_hand':
            for key in z:
                if key.startswith('after_pos_'):scene[key]=scene[key]+[3,0,0]
        q=module.simulate(scene,stage='full',record=True);dp=np.linalg.norm(q['xyz']-T[:,:3,3],axis=1)*1000
        angle=np.rad2deg(Rotation.from_matrix(q['rot'].transpose(0,2,1)@T[:,:3,:3]).magnitude())
        report[mode]=dict(position_mm=[round(float(dp[t]),2) for t in (1,max(1,a-12),a,min(a+15,b-1),b-1)],angle_deg=[round(float(angle[t]),2) for t in (1,max(1,a-12),a,min(a+15,b-1),b-1)], precontact_shift_mm=((q['xyz'][a]-T[a,:3,3])*1000).round(2).tolist(), first_over10mm=next((i for i in range(len(dp)) if dp[i]>10),None), max_rise=q['object_rise_mm'])
    out=base/'support_drift'/meta['variant'];out.mkdir(parents=True,exist_ok=True);(out/(meta['key']+'.json')).write_text(json.dumps(report));print(meta['key'],report['actual']['precontact_shift_mm'],report['no_hand']['precontact_shift_mm'],flush=True)
if __name__=='__main__':
    import itertools
    paths=list(base.glob('passive/*/*/probe.npz'));view={}
    for p in sorted(paths,key=lambda x:x.stat().st_mtime):view[p.parent.name]=p
    with ProcessPoolExecutor(3) as pool:list(pool.map(one,view.values()))
