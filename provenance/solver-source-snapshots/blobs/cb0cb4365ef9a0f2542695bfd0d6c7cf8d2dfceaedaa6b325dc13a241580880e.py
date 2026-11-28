"""Fit native distal patches to their recorded object surface using damped, bounded translations."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
def patch_shift(field,frames,skin,source,want,digits):
    # Select the same material pad vertices on both hands (before/after solve).
    # Each digit supplies two separated sites. Penalise intrusion on the remaining pad vertices.
    n=len(frames);offset=np.zeros((n,3));jac=[];targets=[]
    def surface(x):return field.query(x,frames)
    d=surface(source)
    cuts=np.cumsum([0,*[len(i) for i in skin.tip]])
    chosen=[]
    for i in digits:
        ix=np.arange(cuts[i],cuts[i+1])
        rank=np.argsort(abs(d[:,ix]),axis=1)[:,:min(4,len(ix))]
        chosen.append(ix[rank])
    ids=np.concatenate(chosen,axis=1);row=np.arange(n)[:,None]
    targets=source[row,ids];base=want[row,ids];step=.0008
    inherited=np.clip(d[row,ids],-.0006,.0006)
    for _ in range(5):
        pp=base+offset[:,None];dist=surface(pp)
        J=np.stack([(surface(pp+axis*step)-surface(pp-axis*step))/(2*step) for axis in np.eye(3)],axis=2)
        err=np.clip(dist-inherited,-.025,.025)
        # Highest-penetration vertices on all five digit pads contribute unilateral normal constraints.
        allp=want+offset[:,None];ad=surface(allp);idx=np.argsort(ad,axis=1)[:,:8];pp0=allp[row,idx]
        N=np.stack([(surface(pp0+axis*step)-surface(pp0-axis*step))/(2*step) for axis in np.eye(3)],axis=2)
        mask=ad[row,idx]<-.0012;N*=mask[:,:,None]*1.8
        J=np.concatenate([J,N],axis=1);err=np.concatenate([err,1.8*np.minimum(0,ad[row,idx]+.0012)],1)
        JT=J.transpose(0,2,1);ref=(targets-pp).mean(1)
        delta=np.linalg.solve(JT@J+2*np.eye(3),(-JT@err[:,:,None]+.6*ref[:,:,None]))[:,:,0]
        offset+=np.clip(gaussian_filter1d(delta,2,axis=0,mode='nearest'),-.012,.012)
        offset=np.clip(offset,-.04,.04)
    return offset
