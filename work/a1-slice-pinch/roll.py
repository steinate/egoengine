"""Distribute axial rotation across arm bones while fixing the fingertip grasp."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
def angle(m):return np.arccos(np.clip((np.trace(m,axis1=-2,axis2=-1)-1)*.5,-1,1))
def balance(x,g,prior,names,s,b):
    j=[names.index(s+'_'+n) for n in ('Upperarm','Forearm','Hand')];u,f,w=j;P=g[:,prior['parents'][u],:3,:3];ur,fr,wr=[g[:,i,:3,:3] for i in j];sh,el,ws=[g[:,i,:3,3] for i in j]
    axis=unit(ws-sh);tw=unit(ws-el);N=len(x);grid=np.arange(N);rest=prior['rest'][j,:3,:3];caps=np.deg2rad([155,165,77])-0.025
    # Search the elbow swivel and forearm pronation. Both leave the wrist transform unchanged.
    def mats(a,h,ind):
        a,h=np.broadcast_arrays(a,h);r=R.from_rotvec((axis[ind]*a[...,None]).reshape(-1,3)).as_matrix().reshape(*a.shape,3,3)
        t=R.from_rotvec((tw[ind]*h[...,None]).reshape(-1,3)).as_matrix().reshape(*a.shape,3,3)
        U=r@ur[ind];F=r@t@fr[ind]
        return np.stack([P[ind].swapaxes(-1,-2)@U,U.swapaxes(-1,-2)@F,F.swapaxes(-1,-2)@wr[ind]],-3)
    knots=np.unique(np.r_[np.arange(max(b-78,0),N,4),N-1]);pairs=np.array(np.meshgrid(np.deg2rad(np.arange(-105,106,7)),np.deg2rad(np.arange(-115,116,5)))).reshape(2,-1).T
    a,h=pairs.T;prev=np.zeros(2);out=[]
    for i in knots:
        m=mats(a,h,i);ang=angle(rest.swapaxes(-1,-2)@m)
        cost=5000*(np.maximum(ang-caps,0)**2).sum(1)+.13*a*a+.045*h*h+.15*((pairs-prev)**2).sum(1)+.2*(ang[:,2]/caps[2])**4
        prev=pairs[cost.argmin()];out.append(prev)
    val=np.stack([np.interp(grid,knots,np.array(out)[:,c],left=0) for c in (0,1)],1)
    val=gaussian_filter1d(val,6,axis=0,mode='nearest')
    x[:,j,:3,:3]=mats(*val.T,grid)
    return x
