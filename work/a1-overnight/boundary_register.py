"""Fit a horizontal 3D tabletop edge to corresponding line segments in recorded moving cameras."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

base = Path('/Users/steinate/Documents/Codex/artifacts/a1-overnight/support_boundary')
# Candidate indices are on labeled source frames, in left wrist, right wrist, and head images.
observations = {
    'insert_the_flower_in_vase_right_arm': {
        'head:0': [0,1], 'hand_left:0': [3], 'hand_right:0': [0],
        'hand_right:34': [0], 'hand_left:34': [2], 'hand_left:241': [0],
    }
}

def estimate(k, indices):
    bank = json.loads((base / (k + '.json')).read_text())
    groups = []
    for tag, ids in indices.items():
        entry = bank[tag]
        lines = []
        for i in ids:
            points = np.array(entry['candidates'][i]['p']).reshape(2,2)
            lines.extend(points)
        groups.append((tag, np.array(entry['P']), np.array(lines)))
    # Exact ray planes yield a homogeneous 3D line without assuming its orientation.
    planes = []
    for tag,p,points in groups:
        l = np.cross([*points[0],1],[*points[-1],1])
        plane = p.T @ l
        planes.append(plane / np.linalg.norm(plane[:3]))
    A=np.asarray(planes)
    _,s,v=np.linalg.svd(A)
    horizontal=np.cross(A[0,:3],A[1,:3])
    along=int(np.argmax(abs(horizontal[:2])));across=1-along
    def residual(params,subset):
        h,off,slope=params
        xyz=np.ones((2,4))
        xyz[:,along]=[-.35,.35]
        xyz[:,across]=off+slope*xyz[:,along]
        xyz[:,2]=h
        out=[]
        for tag,p,points in subset:
            uv=xyz@p.T
            line=np.cross(uv[0],uv[1]);line/=np.linalg.norm(line[:2])
            out.extend((points@line[:2]+line[2])/np.sqrt(len(points)/2))
        return np.array(out)
    def fit(g):
        return least_squares(residual,[1.,0.,0.],args=(g,),loss='soft_l1',f_scale=.7)
    final=fit(groups);h,offset,slope=final.x
    checks={}
    for cam in sorted(set(t.split(':')[0] for t,p,points in groups)):
        held=[g for g in groups if g[0].split(':')[0]==cam]
        train=[g for g in groups if g[0].split(':')[0]!=cam]
        if len(set(t.split(':')[0] for t,p,points in train))<2: continue
        z=fit(train);errors=residual(z.x,held)
        checks[cam]=dict(height=z.x[0],holdout_rms_px=float(np.sqrt(np.mean(errors**2))))
    return dict(task=k,height=h,along=along,offset=offset,slope=slope,rms_px=float(np.sqrt(np.mean(final.fun**2))),heldout=checks,segments=indices,source_pose='lmdb.camera2env_pose and original info.json intrinsics')
if __name__=='__main__':
    for k,ids in observations.items():
        record=estimate(k,ids)
        print(json.dumps(record,indent=2));(base/(k+'-triangulated.json')).write_text(json.dumps(record,indent=2))
