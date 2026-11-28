from pathlib import Path
import numpy as np
import sys
from scipy.spatial.transform import Rotation as R
a=Path.home()/'Documents/Codex/artifacts'
k='pick_the_package_on_conveyor'
h=np.load(a/'a1-renderpeople-sample/prior.npz');names=[str(n).split('/')[-1] for n in h['names']]
def fk(x,world):
 g=np.empty_like(x)
 for i,p in enumerate(h['parents']):g[:,i]=(world if p<0 else g[:,p])@x[:,i]
 return g
def report(src):
 z=np.load(src);x=z['local'];g=fk(x,z['world_transform']);print(src.parent)
 for n in ['L_Clavicle','L_Upperarm','L_Forearm','L_Hand','L_Mid1']:
  j=names.index(n);t=x[:,j,:3,:3];rot=R.from_matrix(t[:-1].transpose(0,2,1)@t[1:]).as_rotvec()*180/np.pi
  vel=np.linalg.norm(rot,axis=1);pos=g[:,j,:3,3];lin=np.linalg.norm(np.diff(pos,axis=0),axis=1)*1000
  ix=np.argsort(vel[300:394])[-5:]+300
  print(n,'deg/f + index',[(int(i+1),round(vel[i],1)) for i in ix[::-1]],'max mm/f',round(lin[300:394].max(),2),'accel mm/f²',round(np.linalg.norm(np.diff(pos,n=2,axis=0),axis=1)[300:394].max()*1000,2),'all',round(vel.max(),1),vel.argmax()+1)
if __name__=='__main__':
 for s in [a/'a1-all-grasps/released'/k/'worker.npz',a/'a1-conveyor-grip/aligned'/k/'worker.npz']:report(s)
