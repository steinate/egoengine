"""Recover contact constraints to numerical tolerance without a discontinuity at touch/release."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from body import arm,params,mats,lo,hi
def polish(k,d,arms,target,h,n):
    l=d['local'];g=h.fk(l,d['world_transform'])
    for s,a in arms.items():
        ix,fw=arm(h,l,g,s);q=params(h,l,ix);seed=q.copy();active=a['holdall']
        if not active.any():continue
        w=gaussian_filter1d(maximum_filter1d(active.astype(float),size=33),5)
        w[active]=1
        i=ix[-1];goal=target[:,i,:3,3];R=target[:,i,:3,:3]
        def cost(v):
            pt,rot,_=fw(v)
            return np.c_[(pt-goal)*50,(rot-R).reshape(n,-1)*4,(v-seed)*.05]
        I=np.eye(10)
        for _ in range(24):
            residual=cost(q);J=np.stack([(cost(q+a*1e-5)-residual)/1e-5 for a in I],2)
            jt=J.swapaxes(1,2);grad=(jt@residual[...,None])[...,0]
            freeze=((q<=lo+.00002)&(grad>0))|((q>=hi-.00002)&(grad<0))
            J*=~freeze[:,None];jt=J.swapaxes(1,2)
            dv=np.linalg.solve(jt@J+I*.09,-jt@residual[...,None])[...,0]
            q=np.clip(q+dv/np.maximum(1,np.abs(dv).max(1,keepdims=True)/.07),lo,hi)
        corr=gaussian_filter1d(q-seed,2,axis=0,mode='nearest')
        l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(np.clip(seed+w[:,None]*corr,lo,hi))
