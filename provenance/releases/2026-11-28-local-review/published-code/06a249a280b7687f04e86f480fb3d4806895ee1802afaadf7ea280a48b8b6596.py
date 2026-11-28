from pathlib import Path
import numpy as np,json
from pxr import Usd,UsdGeom
from scipy.ndimage import binary_dilation,binary_erosion,binary_fill_holes,distance_transform_edt
from scipy.spatial import cKDTree
base=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');out=Path('/dev/shm/a1-cloth-review')
for k in ['fold_short_shirts','fold_short_pants','fold_towels']:
 d=base/'a1-layout'/k;fit=json.loads((d/'fit.json').read_text());rec=json.loads((base/'a1-basic-review'/k/'retarget.json').read_text());st=Usd.Stage.Open(fit['source']);mesh=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles'));attr=mesh.GetPointsAttr();faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);n=len(np.load(rec['npz'])['openness']);allp=np.array([np.asarray(attr.Get(i+1)) for i in range(n)])
 payload={'table':np.array(fit['table_corners']),'openness':np.load(rec['npz'])['openness']}
 for s,evs in rec['contacts'].items():
  for j,e in enumerate(evs):
   a,b,old=e['begin'],e['end'],e['vertex'];P=allp[a];p0=P[old];xy=P[:,:2];lo=xy.min(0)-.06;pix=.002;uv=np.rint((xy-lo)/pix).astype(int);occ=np.zeros(uv.max(0)+32,bool)
   # Rasterize projected cloth triangles, including meshes sewn shut around the hem.
   for tri in uv[faces]:
    x0,y0=tri.min(0);x1,y1=tri.max(0);x,y=np.mgrid[x0:x1+1,y0:y1+1];sides=[(x-B[0])*(C[1]-B[1])-(y-B[1])*(C[0]-B[0]) for B,C in zip(tri,np.roll(tri,1,axis=0))]
    occ[x0:x1+1,y0:y1+1]|=(np.min(sides,axis=0)>=0)|(np.max(sides,axis=0)<=0)
   dist=distance_transform_edt(binary_fill_holes(occ))[tuple(uv.T)]*pix
   ids=np.where(dist<.005)[0]
   sample=np.arange(a,b,10);err=np.linalg.norm((allp[sample][:,ids]-allp[a,ids])-(allp[sample,old]-p0)[:,None],axis=2)
   cost=np.linalg.norm(P[ids]-p0,axis=1)+.8*np.quantile(err,.85,axis=0)
   i=int(ids[cost.argmin()]);nbr=np.unique(faces[np.isin(faces,[i]).any(1)]);f0=faces[(faces==i).any(1)]
   offset='_'+s+str(j);payload['id'+offset]=i;payload['point'+offset]=allp[:,i];payload['original'+offset]=allp[:,old]
   payload['surface'+offset]=allp[:,nbr];payload['faces'+offset]=np.searchsorted(nbr,f0)
   print(k,s,j,old,i,'from source mm',np.linalg.norm(P[i]-p0)*1000,'from outline',dist[i]*1000,flush=True)
 np.savez_compressed(out/(k+'-edges.npz'),**payload)
