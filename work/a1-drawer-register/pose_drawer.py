from pathlib import Path
import sys
out=Path(__file__).resolve().parent;sys.path.insert(0,str(out.parent/'a1-all-grasps'))
from lock import *
from gate import spans
from grade import joint_limits
key='push_the_storagefurniture_left_arm_middle';row=specs[key]
src=folder/'sequence'/key/'worker.npz'
z=dict(np.load(src));x=z['local'];gs=fk(x,prior['parents'],z['world_transform']);reg=np.load(out/'registration.npz')
asset=np.load(run/'a1-articulation/meshes/storagefurniture_middle/StorageFurniture7-push.npz');axis=asset['axis']
j=names.index('L_Hand');sk=skins['L'];old=reg['original_root'].copy();new=reg['root'].copy()
old[:,:3,3]+=(old[:,:3,:3]@axis)*reg['old_q'][:,None];new[:,:3,3]+=(new[:,:3,:3]@axis)*reg['q'][:,None]
def tr(M,p):return p@M[:3,:3].T+M[:3,3]
if __name__=='__main__':
 for f in [0,58,100,146]:
  P=tr(np.linalg.inv(old[f]),sk.points(gs[f])*.001);print(f,'pads',np.stack([P[a].mean(0) for a in sk.tip]).round(3).tolist(),'wrist',tr(np.linalg.inv(old[f]),gs[f,j,:3,3]).round(3),'shift', (new[f,:3,3]-old[f,:3,3]).round(3))
