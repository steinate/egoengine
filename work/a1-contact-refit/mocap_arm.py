"""Solve a calibrated bimanual rig with an absolute elbow pole and a minimum-angle wrist."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from arms import unit,turn
from swivel import degrees,col

def package_fit(x,g,prior,world,cam,shape,shift,frames,side_name="L",ramp=None):
    x=x.copy();names=[q.split('/')[-1] for q in prior['names']]
    sh,el,wr,sp=[names.index(n) for n in (side_name+'_Upperarm',side_name+'_Forearm',side_name+'_Hand','Spine02')];par=prior['parents'];rest=prior['rest']
    t=((frames-267)/41).clip(0,1);dr=((t*t*(3-2*t)) if ramp is None else ramp)[:,None]*shift;x[:,0,:3,3]+=dr@np.linalg.inv(world[:3,:3]).T
    S=g[:,sh,:3,3]+dr;W=g[:,wr,:3,3];L=np.linalg.norm(g[:,sh,:3,3]-g[:,el,:3,3],axis=1);l=np.linalg.norm(g[:,el,:3,3]-W,axis=1)
    axis=unit(W-S);d=np.clip(np.linalg.norm(W-S,axis=1),abs(L-l)+1e-5,L+l-1e-5);W=S+axis*d[:,None];foot=S+axis*((L*L-l*l+d*d)/(2*d))[:,None];rad=np.sqrt(np.maximum(0,L*L-np.linalg.norm(foot-S,axis=1)**2))
    side=unit(g[:,sh,:3,3]-g[:,names.index(('R' if side_name=='L' else 'L')+'_Upperarm'),:3,3]);pole=unit(side-axis*((side*axis).sum(1,keepdims=True)));perp=np.cross(axis,pole)
    angles=np.deg2rad(np.arange(-172,173,4));ts=np.deg2rad(np.arange(-45,46,5));bone=unit(x[0,wr,:3,3]);tw=Rot.from_rotvec(ts[:,None]*bone).as_matrix()
    lnorm=np.array([np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)])
    def frame(u,v):
        u=unit(u);n=unit(np.cross(u,v));return np.stack([u,n,np.cross(u,n)],-1)
    def candidate(f,aa,tt):
        E=foot[f]+rad[f]*(pole[f]*np.cos(aa)[:,None]+perp[f]*np.sin(aa)[:,None])
        original=frame(g[f,el,:3,3]-g[f,sh,:3,3],W[f]-g[f,el,:3,3])
        Qu=frame(E-S[f],W[f]-E)@original.T;U=Qu@g[f,sh,:3,:3]
        desired=g[f,wr,:3,:3]@rest[wr,:3,:3].T
        G=turn(desired@bone,W[f]-E)@desired
        FF=G[:,None]@tt
        return E,g[f,par[sh],:3,:3].T@U,col(U[:,None])@FF,col(FF)@g[f,wr,:3,:3]
    bank=prior['local'][:,[sh,el,wr],:3,:2].reshape(-1,18)
    weighting=np.repeat([1.,.8,.65],6)
    mocap=cKDTree(bank*weighting)
    Cs=[];Tw=[];Cc=[];z=shape['z']
    for f in range(len(x)):
        E,up,fore,wrist=candidate(f,angles,tw);aw=degrees(rest[wr,:3,:3].T@wrist);af=degrees(rest[el,:3,:3].T@fore);au=degrees(rest[sh,:3,:3].T@up)
        joint=15*(aw-68).clip(0)**2+4*(af-154).clip(0)**2+.015*(aw**2+af**2)+.018*np.rad2deg(ts)**2
        candidates=np.concatenate([np.broadcast_to(up[:,None,:,:2],fore[:,:,:,:2].shape).reshape(len(angles),len(ts),6),fore[:,:,:,:2].reshape(len(angles),len(ts),6),wrist[:,:,:,:2].reshape(len(angles),len(ts),6)],axis=-1)
        dist=mocap.query((candidates*weighting).reshape(-1,18),k=1)[0].reshape(joint.shape)
        joint+=100*dist**2
        Tw.append(joint);cost=joint.min(1)+8*(au-149).clip(0)**2+.023*au**2
        pp=np.linspace(E,np.broadcast_to(W[f],E.shape),13);p=(pp-dr[f]-g[f,sp,:3,3])@g[f,sp,:3,:3]@shape['chest'].T
        ti=((p[:,:,2]-z[0])/(z[1]-z[0])).clip(0,len(z)-1.0001);ii=ti.astype(int);weight=ti-ii
        support=shape['support'][ii]*(1-weight[:,:,None])+shape['support'][ii+1]*weight[:,:,None]
        clear=np.maximum.reduce([(p[:,:,:2]@lnorm-support).max(-1),z[0]-p[:,:,2],p[:,:,2]-z[-1]])
        cost+=2e6*(.05-clear.min(0)).clip(0)**2+5e5*(-((E-foot[f])@side[f])-.018).clip(0)**2
        pts=np.concatenate([np.linspace(np.broadcast_to(S[f],E.shape),E,8),pp[:9]])-cam[f];ax=unit(W[f]-cam[f]);dist=np.linalg.norm(pts-(pts@ax)[:,:,None]*ax,axis=-1)
        cost+=3e6*(.083-dist.min(0)).clip(0)**2+1.5e4*(E[:,2]-S[f,2]+.03).clip(0)**2
        Cs.append(cost)
    def path(cost,angles,penalty):
        prev=cost[0];back=[];trans=penalty*np.rad2deg(angles[:,None]-angles[None])**2
        for c in cost[1:]:
            q=prev[:,None]+trans;j=q.argmin(0);prev=q[j,np.arange(len(j))]+c;back.append(j)
        ids=[prev.argmin()]
        for j in back[::-1]:ids.append(j[ids[-1]])
        return np.array(ids[::-1])
    ids=path(Cs,angles,1.2);it=path(np.array(Tw)[np.arange(len(x)),ids],ts,.9)
    a=gaussian_filter1d(angles[ids],2.3,mode='nearest');b=gaussian_filter1d(ts[it],2.3,mode='nearest')
    for f in range(len(x)):
        _,u,v,w=candidate(f,a[f:f+1],Rot.from_rotvec(b[f:f+1,None]*bone).as_matrix());x[f,[sh,el,wr],:3,:3]=[u[0],v[0,0],w[0,0]]
    return x,float(np.percentile(np.array(Cs)[np.arange(len(x)),ids],96))
