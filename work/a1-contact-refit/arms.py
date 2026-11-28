"""Fit a fixed-length two-bone chain and choose a continuous redundant elbow swivel."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def unit(v):
    return v / np.maximum(1e-10, np.linalg.norm(v,axis=-1,keepdims=True))


def turn(a,b):
    a,b=unit(a),unit(b)
    v=np.cross(a,b)
    return Rotation.from_rotvec(unit(v)*np.arctan2(np.linalg.norm(v,axis=-1),(a*b).sum(-1))[...,None]).as_matrix()


def apply_ik(local,g,side,names,parents,target,wrist_R,body_risk):
    sh,el,wr=[names.index(side+'_'+k) for k in ('Upperarm','Forearm','Hand')]
    S,E,W=[g[:,j,:3,3] for j in (sh,el,wr)]
    lateral=unit(g[:,names.index('R_Upperarm'),:3,3]-g[:,names.index('L_Upperarm'),:3,3])*(1 if side=='R' else -1)
    l1=np.linalg.norm(E-S,axis=1);l2=np.linalg.norm(W-E,axis=1)
    axis=unit(target-S);d=np.clip(np.linalg.norm(target-S,axis=1),abs(l1-l2)+.00001,l1+l2-.00001)
    wt=S+axis*d[:,None];along=(l1*l1+d*d-l2*l2)/(2*d)
    foot=S+axis*along[:,None]
    radius=np.sqrt(np.maximum(1e-12,l1*l1-along*along))
    source_axis=unit(W-S)
    perp=unit(E-S-source_axis*((E-S)*source_axis).sum(-1,keepdims=True))
    pole=(turn(source_axis,axis)@perp[...,None])[...,0]
    tangent=np.cross(axis,pole)
    deg=np.arange(-144,145,4);rad=np.deg2rad(deg)
    elbows=foot[:,None]+radius[:,None,None]*(pole[:,None]*np.cos(rad)[None,:,None]+tangent[:,None]*np.sin(rad)[None,:,None])
    inward=-((elbows-foot[:,None])*lateral[:,None]).sum(-1)
    centre=(g[:,names.index('R_Upperarm'),:3,3]+g[:,names.index('L_Upperarm'),:3,3])/2
    clearance=((elbows-centre[:,None])*lateral[:,None]).sum(-1)
    high=elbows[:,:,2]-S[:,None,2]+.035
    penalty=(np.maximum(0,inward-.007)*180)**2+(np.maximum(0,.09-clearance)*(130+100*body_risk[:,None]))**2+(high.clip(0)*50)**2
    penalty+=.005*deg[None]**2
    transition=.17*(deg[:,None]-deg[None,:])**2
    cost=penalty[0];path=[]
    for frame in penalty[1:]:
        m=cost[:,None]+transition;ind=m.argmin(0);path.append(ind);cost=m[ind,np.arange(len(deg))]+frame
    state=[int(cost.argmin())]
    for ind in path[::-1]:state.append(int(ind[state[-1]]))
    angles=gaussian_filter1d(rad[np.array(state[::-1])],2.2,mode='nearest')
    dest=foot+radius[:,None]*(pole*np.cos(angles)[:,None]+tangent*np.sin(angles)[:,None])
    # Use full arm-plane frames so axial roll stays consistent when the elbow moves.
    def frame(a,b):
        u=unit(a);v=unit(np.cross(a,b));return np.stack([u,v,np.cross(u,v)],axis=-1)
    Q=frame(dest-S,wt-dest)@frame(E-S,W-E).transpose(0,2,1)
    upper=Q@g[:,sh,:3,:3];fore=turn((Q@(W-E)[...,None])[...,0],wt-dest)@Q@g[:,el,:3,:3]
    local[:,sh,:3,:3]=g[:,parents[sh],:3,:3].transpose(0,2,1)@upper
    local[:,el,:3,:3]=upper.transpose(0,2,1)@fore
    local[:,wr,:3,:3]=fore.transpose(0,2,1)@wrist_R
    return angles,wt
