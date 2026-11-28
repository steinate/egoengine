"""Expose the source support and hand-object registration used for narrow contact searches."""
from carry_probe import *
from scipy.spatial.transform import Rotation as R
def probe(k,j,v):
 e=specs[k]['windows'][j];z=np.load(worker_path(k,v));g=fk(z['local'],prior['parents'],z['world_transform']);T=None
 try:tri,T=extract(k,j)
 except Exception as err:print('extract error',str(err));return
 print('stage',specs[k]['input']['stage'],'span',np.ptp(tri.reshape(-1,3),axis=0),'frames',e,flush=True);f=(e['start']+e['end_exclusive'])//2;print('T',np.round(T[f],3))
 for s in ('L','R'):
  sk=skins[s];V=sk.points(g[f])*.001;X=np.linalg.inv(T[f]);P=V@X[:3,:3].T+X[:3,3];print(s,np.round(np.stack([P[ii].mean(0) for ii in sk.tip]),3),flush=True)
