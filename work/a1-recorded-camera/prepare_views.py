"""Resolve the rare recorded cameras that look at the avatar from outside."""
from pathlib import Path
import json,sys,shutil
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'a1-layout'))
from prepare import h,fk
def unit(x):return x/np.linalg.norm(x)
for key,r in json.loads((root/'body-view.json').read_text()).items():
    if not r['full_body']:continue
    original=root/'tasks'/key
    m=json.loads((original/'input.json').read_text())
    for kind in ['aligned','eyes']:
        dest=root/kind/key;dest.mkdir(exist_ok=True,parents=True)
        data=dict(np.load(original/'extrinsics.npz'))
        result={**m,'full_body':kind=='aligned','view':kind}
        if kind=='eyes':
            # The source motion defines the head position. Keep a single gaze
            # target for the shot, selected from wrists near recorded contact.
            w=np.load(m['worker']);g=fk(w['local'],w['world_transform'])
            pts=g[:,:,:3,3];eyes=pts[:,[h.idx('L_Eye'),h.idx('R_Eye')]].mean(axis=1)
            arms=pts[:,[h.idx('L_Hand'),h.idx('R_Hand')]]
            # Use the wrist with greater motion in this single-arm articulation.
            moving=int(np.argmax(np.linalg.norm(np.diff(arms,axis=0),axis=2).sum(0)))
            sample=arms[len(arms)//4:7*len(arms)//8,moving]
            focus=np.median(sample,axis=0);direction=unit(focus-np.median(eyes,axis=0))
            right=unit(np.cross(direction,[0,0,1.]));up=unit(np.cross(right,direction))
            cv=np.tile(np.eye(4),(len(eyes),1,1));cv[:,:3,:3]=np.column_stack((right,-up,direction))
            cv[:,:3,3]=eyes
            data.update(T_world_from_camera_cv=cv,T_camera_cv_from_world=np.linalg.inv(cv),T_world_from_camera_usd=cv@np.diag([1.,-1.,-1.,1.]))
            result.update(camera_source='Worker left/right eye joint midpoint; upright fixed gaze',first_camera_to_world_cv=cv[0].tolist(),convention='Worker binocular midpoint, OpenCV camera, source intrinsics',fixed_focus_world_m=focus.tolist(),crosscheck={})
            np.savez_compressed(dest/'extrinsics.npz',**data)
        else:shutil.copyfile(original/'extrinsics.npz',dest/'extrinsics.npz')
        (dest/'input.json').write_text(json.dumps(result,indent=1))
