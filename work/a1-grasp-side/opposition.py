"""Detect two distinct contact patches without averaging normals across a wrapped finger."""
import numpy as np
from scipy.spatial import cKDTree
def supported(p,normal,radius):
 if len(p)<3:return []
 # A small coherent patch needs at least three spatially distinct skin contacts.
 idx=np.unique(np.round(p,5),axis=0,return_index=True)[1];p=p[idx];normal=normal[idx]
 if len(p)<3:return []
 near=cKDTree(p).query_ball_point(p,radius)
 patches=[]
 for j,ids in enumerate(near):
    ids=np.asarray(ids);ids=ids[(normal[ids]@normal[j])>.70]
    if len(ids)>=3:
       nn=normal[ids].mean(0);patches.append(np.r_[p[ids].mean(0),nn/max(.00001,np.linalg.norm(nn))])
 return np.asarray(patches)
def opposed(patches):
 thumb=patches[0]
 if not len(thumb):return False
 for other in patches[1:]:
    if not len(other):continue
    ray=thumb[:,None,:3]-other[None,:,:3];span=np.linalg.norm(ray,axis=2);ray/=np.maximum(span,.00001)[:,:,None];facing=thumb[:,3:]@other[:,3:].T
    if np.any((span>.0035)&(facing<-.34)&((ray*thumb[:,None,3:]).sum(2)>.18)&((ray*other[None,:,3:]).sum(2)<-.18)):return True
 return False
