"""Use native clavicle protraction to accommodate near-limit reaches without changing any bone length."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
def stable_direction(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-10)
def protract(x,g,s,desired,parents,names,fk,world):
    u,e,w=[names.index(s+'_'+v) for v in ('Upperarm','Forearm','Hand')];cl=int(parents[u]);assert names[cl]==s+'_Clavicle'
    S=g[:,u,:3,3];C=g[:,cl,:3,3];W=desired[:,:3,3];armspan=np.linalg.norm(S-g[:,e,:3,3],axis=1)+np.linalg.norm(g[:,e,:3,3]-g[:,w,:3,3],axis=1);span=np.linalg.norm(S-C,axis=1);reach=np.linalg.norm(W-C,axis=1)
    old=stable_direction(S-C);target=stable_direction(W-C);angle=np.arccos(np.clip((old*target).sum(1),-1,1));allowed=np.arccos(np.clip((span**2+reach**2-(armspan-.003)**2)/np.maximum(2*span*reach,1e-9),-1,1))
    turn=np.clip(angle-allowed,0,np.deg2rad(26));turn=gaussian_filter1d(maximum_filter1d(turn,5),.85);axis=stable_direction(np.cross(old,target));rot=Rotation.from_rotvec(axis*turn[:,None]).as_matrix();P=g[:,parents[cl],:3,:3];x[:,cl,:3,:3]=P.transpose(0,2,1)@rot@g[:,cl,:3,:3]
    return fk(x,parents,world)
