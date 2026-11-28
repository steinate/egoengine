"""Use redundant forearm twist and the jacket envelope to select a continuous elbow solution."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from arms import unit

def col(m):return np.swapaxes(m,-1,-2)
def degrees(mat):
    return np.rad2deg(np.arccos(((np.trace(mat,axis1=-2,axis2=-1)-1)*.5).clip(-1,1)))

def resolve(local,g,prior,side,shape,frame_id):
    names=[x.split('/')[-1] for x in prior['names']];index=names.index
    sh,el,wr=[index(side+'_'+n) for n in ('Upperarm','Forearm','Hand')];sp=index('Spine02')
    parent=prior['parents'];rest=prior['rest'];angles=np.deg2rad(np.arange(-156,157,4));twists=np.deg2rad(np.arange(-90,91,5))
    atlas=np.stack([np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)])
    s,e,w=[g[:,j,:3,3] for j in (sh,el,wr)]
    torso=g[:,sp];local_to_world=torso[:,:3,:3]@shape['chest'].T.T
    lat=unit(g[:,index('R_Upperarm'),:3,3]-g[:,index('L_Upperarm'),:3,3])*(1 if side=='R' else -1)
    bone=unit(local[0,wr,:3,3]);T=R.from_rotvec(twists[:,None]*bone).as_matrix()
    Z=shape['z'];edge=shape['support'];camera=frame_id
    costs=[];choices=[];ids=np.arange(len(angles));axis=unit(w-s)
    for f in range(len(g)):
        Q=R.from_rotvec(angles[:,None]*axis[f]).as_matrix()
        E=s[f]+(Q@(e[f]-s[f])).reshape(-1,3);gu=Q@g[f,sh,:3,:3];gf=Q@g[f,el,:3,:3]
        upper=degrees(rest[sh,:3,:3].T@g[f,parent[sh],:3,:3].T@gu)
        fore=degrees(rest[el,:3,:3].T@local[f,el,:3,:3]@T)
        wrist=degrees(rest[wr,:3,:3].T@col(gf[:,None]@T)@g[f,wr,:3,:3])
        joint=2.0*np.maximum(wrist-69,0)**2+1.3*np.maximum(fore[None]-152,0)**2+.012*wrist**2+.013*np.rad2deg(twists)[None]**2
        sel=joint.argmin(1);choices.append(sel)
        cost=joint[ids,sel]+2.8*np.maximum(upper-149,0)**2+.035*upper**2
        u=np.linspace(0,1,13)[:,None,None];cloud=(1-u)*E[None]+u*w[f]
        p=(cloud-torso[f,:3,3])@torso[f,:3,:3]@shape['chest'].T
        t=((p[:,:,2]-Z[0])/(Z[1]-Z[0])).clip(0,len(Z)-1.000001);i=t.astype(int);a=t-i
        support=edge[i]*(1-a[:,:,None])+edge[i+1]*a[:,:,None]
        clear=np.maximum.reduce([(p[:,:,:2]@atlas-support).max(-1),Z[0]-p[:,:,2],p[:,:,2]-Z[-1]])
        depth=(.043-clear.min(0)).clip(0)
        foot=s[f]+axis[f]*np.dot(e[f]-s[f],axis[f]);inward=-((E-foot)@lat[f])
        cost+=3e6*depth**2+3e5*np.maximum(0,inward-.01)**2+.0018*np.rad2deg(angles)**2
        # Prevent the sleeve from sitting between the camera and the grasp.
        optical=unit(w[f]-camera[f]);v=cloud[1:-3]-camera[f];dist=np.linalg.norm(v-(v@optical)[...,None]*optical,axis=-1)
        cost+=8e4*np.maximum(0,.055-dist.min(0))**2
        costs.append(cost)
    transition=.23*np.rad2deg(angles[:,None]-angles[None])**2;cost=costs[0];back=[]
    for c in costs[1:]:
        v=cost[:,None]+transition;j=v.argmin(0);back.append(j);cost=v[j,ids]+c
    ids0=[cost.argmin()]
    for j in back[::-1]:ids0.append(j[ids0[-1]])
    path=np.array(ids0[::-1]);angles0=gaussian_filter1d(angles[path],2,mode='nearest')
    twist0=gaussian_filter1d(twists[np.array(choices)[np.arange(len(g)),path]],2.5,mode='nearest')
    Q=R.from_rotvec(angles0[:,None]*axis).as_matrix();B=R.from_rotvec(twist0[:,None]*bone).as_matrix()
    local[:,sh,:3,:3]=col(g[:,parent[sh],:3,:3])@Q@g[:,sh,:3,:3]
    local[:,el,:3,:3]=local[:,el,:3,:3]@B
    local[:,wr,:3,:3]=col(Q@g[:,el,:3,:3]@B)@g[:,wr,:3,:3]
    return angles0,twist0
