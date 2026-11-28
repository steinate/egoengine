from pathlib import Path
import sys,json,numpy as np
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');D=R/'a1-generic-parcel';sys.path.insert(0,str(R/'a1-slender-grip'));from audit import fk
from scipy.spatial.transform import Rotation
rig=np.load(R/'human41/output/worker-mocap-prior.npz');names=[n.split('/')[-1] for n in rig['names']];w=names.index('L_Hand');e=names.index('L_Forearm')
for ep in ['episode_000016','episode_000003']:
 p=D/'pick_the_package_on_conveyor'/ep;c=json.loads((p/'human/config.json').read_text());z=np.load(p/'human/worker.npz');g=fk(z['local'],rig['parents'],z['world_transform']);O=np.load(p/'object_world.npy');H=O@np.array(c['object_from_hand']);error=np.linalg.norm(g[:,w,:3,3]-H[:,:3,3],axis=1)*1000;a=c['events']['contact_established_by']
 q=np.array(c['joint_parameters_rad']);worst=int(a+np.argmax(error[a:]));print(ep,'events',c['events'],'worst',worst,error[worst],'qdeg',np.rad2deg(q[worst]).round(2).tolist(),'pos',g[worst,w,:3,3].tolist(),'desired',H[worst,:3,3].tolist())
 for name,v in [('hand',g[:,w,:3,3]),('elbow',g[:,e,:3,3]),('object',O[:,:3,3])]:
  dx=np.linalg.norm(np.diff(v,axis=0),axis=1)*1000;dd=np.linalg.norm(np.diff(v,n=2,axis=0),axis=1)*1000;print(name,'speed',dx.max(),int(dx.argmax()),'acc',dd.max(),int(dd.argmax()))
 print('contact error firstlast',error[a:a+8],error[-8:]);print('root range',np.ptp(z['local'][:,0,:3,3],axis=0))
