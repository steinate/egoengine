"""Retain the recorded wrist trajectory and open the native fingers smoothly outside a grasp."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from audit import Skin,fk,hits
from transport import mix
from scipy.ndimage import maximum_filter1d
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ease(x):
    x=np.clip(x,0,1)
    return x*x*x*(10+x*(-15+x*6))
def prepare(cache,selected,k):
    report=json.loads((cache/selected/k/'verified.json').read_text())
    d=dict(np.load(cache/selected/k/'worker.npz'));local=d['local']
    h=np.load(cache.parent/'a1-renderpeople-sample/prior.npz');rest=h['rest'];n=len(local)
    inputs=json.loads((cache.parent/'a1-camera-release/release/final'/k/'config.json').read_text())
    proof={}
    for side in {x['source']['side'] for x in report['events']}:
        sk=Skin(cache/f'a1-slender-grip/skin-{side}.npz',h,side)
        js=[sk.names.index(side+'_'+digit+str(i)) for digit in ('Thumb','Index','Mid','Ring','Pinky') for i in (1,2,3)]
        g=fk(local,h['parents'],d['world_transform'])
        def blocked(g,f):
            v=sk.points(g[f]);return bool(hits(v[sk.faces[1]],v[sk.faces[2]]))
        spans=[(ev['source']['start'],ev['source']['stop']) for ev in report['events'] if ev['source']['side']==side]
        exclude=np.zeros(n,bool);hold=exclude.copy()
        for b,e in spans:hold[b:e]=True
        for ev in inputs['interaction_windows']:
            if ev['side']==side:
                b=ev.get('begin',ev.get('start'));e=ev.get('end',ev.get('end_exclusive'))
                if (b,e) not in spans:exclude[max(b-18,0):e+18]=True
        before=[f for f in range(n) if not exclude[f] and blocked(g,f)]
        # Hand at relaxed rest or in transition; no other active grip is touched.
        needs=np.zeros(n);needs[before]=1
        influence=maximum_filter1d(needs,19)
        from scipy.ndimage import distance_transform_edt
        if influence.any():influence=ease(1-distance_transform_edt(influence==0)/16)
        src=local[:,js,:3,:3].copy()
        sign=1 if side=='R' else -1
        finger_rot=[]
        for finger in range(5):
            # Abduction and slight flexion leave the interdigital spaces open.
            flex=[.10,.20,.26,.32,.38][finger]
            for i in range(3):
                bend=Rotation.from_rotvec([0.,0.,sign*flex*(1 if i==0 else .68 if i==1 else .46)]).as_matrix()
                finger_rot.append(bend)
        idle=rest[js,:3,:3]@np.stack(finger_rot)
        neutral=mix(src,np.broadcast_to(idle,src.shape),influence[:,None,None])
        dest=neutral.copy()
        for b,e in spans:
            for end,left in ((b,True),(e-1,False)):
                idx=np.arange(max(0,b-22),b) if left else np.arange(e,min(n,e+22))
                amount=ease(1-abs(idx-end)/23)
                dst=np.broadcast_to(src[end],dest[idx].shape)
                dest[idx]=mix(neutral[idx],dst,amount[:,None,None])
        free=~(hold|exclude)
        local[np.flatnonzero(free)[:,None],js,:3,:3]=dest[free]
        g=fk(local,h['parents'],d['world_transform'])
        bad=[f for f in range(n) if not exclude[f] and blocked(g,f)]
        proof[side]=dict(frames_checked=int((~exclude).sum()),excluded_other_action_frames=int(exclude.sum()),before=len(before),after=len(bad),bad=bad)
    out=cache/'final'/k;out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'worker.npz',**d)
    report.update(selection=selected,release_solver_sha256=sha(Path(__file__)),worker=sha(out/'worker.npz'),whole_episode_index_middle=proof)
    print(k,[(s,v['before'],v['after']) for s,v in proof.items()],flush=True)
    (out/'config.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    root=Path.home()/'Documents/Codex/artifacts/a1-slender-grip'
    for pair in sys.argv[1:]:
        method,key=pair.split('/');prepare(root,method,key)
