"""Locate each wrist acceleration peak relative to the measured object at the same timestamp."""
from scipy.spatial.transform import Rotation as R
from qualification import *
from material_grasp import material
def probe(k,v):
 e=specs[k]['windows'][0];s=e['side'][0].upper();z=np.load(worker_path(k,v));g=fk(z['local'],prior['parents'],z['world_transform']);w=g[:,names.index(s+'_Hand')];geo=Geometry(run,dict(specs[k]['input'],key=k));T=material(geo,e,z);a=e['start'];b=e['end_exclusive']
 ref=T@np.linalg.solve(T[(a+b)//2],w[(a+b)//2]);print(k,v,'window',a,b,'directions',np.round(np.ptp(T[:,:3,3],axis=0),3))
 for name,mat in [('wrist',w),('attached',ref)]:
  acc=np.linalg.norm(np.diff(mat[:,:3,3],n=2,axis=0),axis=1)*1000
  print(name,[(int(i+1),round(acc[i],1)) for i in np.argsort(-acc)[:10]],flush=True)
 rel=T@np.linalg.inv(T[0]);rv=R.from_matrix(rel[:,:3,:3]).as_rotvec();axis=unit(rv[np.argmax(np.linalg.norm(rv,axis=1))]);theta=np.rad2deg(np.unwrap(rv@axis));print('hinge raw',[(i,round(theta[i],1),np.round(T[i,:3,3],4).tolist()) for i in [0,90,190,*range(239,252),270]],flush=True)
