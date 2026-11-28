from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.spatial.transform import Rotation
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');D=R/'a1-generic-parcel';sys.path.insert(0,str(R/'a1-slender-grip'));from audit import fk,Skin,hits
rig=np.load(R/'human41/output/worker-mocap-prior.npz');rest=rig['rest'];parents=rig['parents'];names=[v.split('/')[-1] for v in rig['names']]
for ep in sys.argv[1:]:
 p=D/'pick_the_package_on_conveyor'/ep/'human';z=np.load(p/'worker.npz');x=z['local'];g=fk(x,parents,z['world_transform']);n=len(x);result={}
 for side in ['L','R']:
  sk=Skin(R/f'a1-slender-grip/skin-{side}.npz',rig,side);w=names.index(side+'_Hand');cache={};cross=[]
  for f in range(n):
   local=np.linalg.inv(g[f,w])@g[f,sk.bones];key=np.round(local,6).tobytes()
   if key not in cache:
    v=sk.points(g[f]);cache[key]=sum(hits(v[a],v[b]) for i,a in enumerate(sk.faces) for b in sk.faces[i+1:])
   if cache[key]:cross.append(f)
  ids=np.array([[names.index(side+'_'+d+str(j)) for j in [1,2,3]] for d in ['Index','Mid','Ring','Pinky']]);rel=rest[ids,:3,:3].swapaxes(-1,-2)@x[:,ids,:3,:3];bend=np.rad2deg(np.arctan2(-rel[:,:,:,0,1],rel[:,:,:,0,0]))*(1 if side=='R' else -1)
  hi=np.array([[68,85,65],[80,85,65],[84,85,65],[91,85,65]]);bad=np.flatnonzero(((bend<-.1)|(bend>hi+.1)).any(axis=(1,2)))
  thumb=[names.index(side+'_Thumb'+str(j)) for j in [1,2,3]];rr=rest[thumb,:3,:3].swapaxes(-1,-2)@x[:,thumb,:3,:3];cone=Rotation.from_matrix(rr.reshape(-1,3,3)).magnitude().reshape(n,3)*180/np.pi
  u,e,w=[names.index(side+'_'+j) for j in ['Upperarm','Forearm','Hand']];aa=g[:,e,:3,3]-g[:,u,:3,3];bb=g[:,w,:3,3]-g[:,e,:3,3];elbow=np.rad2deg(np.arccos(np.clip((aa*bb).sum(1)/np.linalg.norm(aa,axis=1)/np.linalg.norm(bb,axis=1),-1,1)))
  wr=rest[w,:3,:3].T@x[:,w,:3,:3];flex=np.rad2deg(np.arctan2(-wr[:,0,1],wr[:,1,1]));dev=np.rad2deg(np.arcsin(np.clip(wr[:,2,1],-1,1)))
  result[side]={'cross_frames':cross,'checked_frames':n,'unique_skin_states':len(cache),'finger_flex_bad_frames':bad.tolist(),'thumb_cone_max_deg':cone.max(0).tolist(),'thumb_cone_bad_frames':np.flatnonzero((cone>np.array([68,55,65])+.1).any(1)).tolist(),'elbow_range_deg':[float(elbow.min()),float(elbow.max())],'wrist_flex_range_deg':[float(flex.min()),float(flex.max())],'wrist_dev_range_deg':[float(dev.min()),float(dev.max())]}
 out={'episode':ep,'worker_sha256':hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest(),'sides':result,'scene_collision':'not_certified','passive_physics':'not_run'}
 (p/'full-audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
