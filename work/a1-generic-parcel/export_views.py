"""Export calibrated views; no motion or source trajectory modifications."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');D=R/'a1-generic-parcel'
sys.path.insert(0,str(R/'a1-slender-grip'))
from audit import fk

def look(o,t):
 z=o-t;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);T=np.eye(4);T[:3,:3]=np.stack([x,np.cross(z,x),z],1);T[:3,3]=o;return T
for ep in sys.argv[1:]:
 p=D/'pick_the_package_on_conveyor'/ep;z=np.load(p/'trajectory.npz');src=json.loads((p/'episode.json').read_text());w=np.load(p/'human/worker.npz');n=len(z['frame_index'])
 K=np.diag([640/src['raw_head']['width'],360/src['raw_head']['height'],1.])@z['K_head']
 rig=np.load(R/'human41/output/worker-mocap-prior.npz');g=fk(w['local'],rig['parents'],w['world_transform']);names=[s.split('/')[-1] for s in rig['names']]
 center=np.mean(np.vstack([z['package_0/translation'],g[:,names.index('Spine02'),:3,3]]),axis=0)
 # Level roll and frontal world axis, elevated to see over the conveyor housing.
 front=look(center+np.array([0,1.65,.8]),center+np.array([0,0,.08]))
 for v,T,k in [('ego',z['camera2env_head'],[K[0,0],K[1,1],K[0,2],K[1,2]]),('front',np.repeat(front[None],n,0),[450,450,320,180])]:
  path=p/'human'/v
  np.savez_compressed(path/'extrinsics.npz',T_world_from_camera_usd=T,T_world_from_camera_cv=T@np.diag([1,-1,-1,1]),K_fx_fy_cx_cy=np.tile(k,(n,1)),timestamp_s=z['published_timestamp_s'])
 (p/'human/view-export.json').write_text(json.dumps({'raw_resolution':src['raw_head'],'output_resolution':[640,360],'raw_K':z['K_head'].tolist(),'output_K':K.tolist(),'ego_extrinsics':'Unmodified camera2env_head','front':front.tolist(),'exporter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
 print(ep,'corrected intrinsics',K.tolist())
