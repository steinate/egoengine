"""Compare original and upright Worker contacts in world coordinates for every frame."""
from pathlib import Path
import json,numpy as np,sys
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent/'human41'))
from human_control import Human
h=Human()
ids=[h.idx(s+'_'+k) for s in ['L','R'] for k in ['Hand','Thumb3','Index3','Mid3','Ring3','Pinky3']]
chain=set(ids)
for j in list(ids):
    while h.parents[j]>=0:
        j=h.parents[j];chain.add(j)
def poses(a):
    m={}
    for j in sorted(chain):
        p=h.parents[j];m[j]=(a['world_transform'] if p<0 else m[p])@a['local'][:,j].astype(float)
    return np.stack([m[j] for j in ids],axis=1)
def all_joints(p):
    with np.load(p) as f:return {'world_transform':f['world_transform'],'local':f['local']}
for r in json.loads((root/'tasks.json').read_text()):
    d=root/r['key'];f=json.loads((d/'fit.json').read_text());x=poses(all_joints(f['source_worker']));y=poses(all_joints(d/'worker.npz'))
    e=np.linalg.norm(x[:,:,:3,3]-y[:,:,:3,3],axis=-1)
    diff=float(e.max());print(r['key'],diff,flush=True)
    assert diff<.001
    (d/'hand-check.json').write_text(json.dumps(dict(frames=len(x),max_hand_and_finger_joint_displacement_m=diff,fit_token=(d/'fit.json').stat().st_mtime_ns)))
