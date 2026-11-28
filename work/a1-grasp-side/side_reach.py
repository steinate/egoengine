"""Trust-region IK for a grasp transported rigidly with a recorded object."""
from targets import *
from shoulder import humeral
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from replan import euler,D,axis
from joints import exp,logrot
from solve import smooth
from threadpoolctl import threadpool_limits
import os
def solve(k,name,side,angle,step=15):
 m,d,h,g,e,b,end,tri,T,c,u=frames(k,name,side);N=len(g);times=np.arange(N);js=[h.idx(side+'_'+s) for s in ['Clavicle','Upperarm','Forearm','Hand']];l=d['local'];P=g[:,h.parents[js[0]]];R0=h.rest[js,:3,:3];bone=h.rest[js[2],:3,3];bone=bone/np.linalg.norm(bone)
 stage=angle.split(':')
 if len(stage)==1:
    phase=smooth((times-max(0,b-80))/max(1,min(63,b-6)))*(smooth((end+42-times)/36) if end<N else 1)
    goal=g[:,js[-1]].copy();w=goal.copy();M=np.eye(4);M[:3,:3]=Rotation.from_euler('z',float(angle),degrees=True).as_matrix();M[:3,3]=c-M[:3,:3]@c;M=np.linalg.inv(T[b])@M@T[b];gg=T@M@np.linalg.inv(T)@w
 else:
    version,refid=stage;ft=int(refid)
    if version=='bridge':
       bridge=np.load(out/'bridges'/k/(refid+'.npz'));D0=np.load(out/str(bridge['version'])/'final'/k/'worker.npz');l=D0['local'].copy();d['local']=l;gc=h.fk(l,d['world_transform']);w=gc[:,js[-1]];goal=w.copy();gg=bridge['wrist']
    elif version=='proto':
       proto=np.load(out/'library'/k/(refid+'.npz'));w=g[:,js[-1]];goal=w.copy();gg=T@np.linalg.inv(T[b])@proto['wrist']
    else:
       root=out/version/'final'/k;D0=np.load(root/'worker.npz');l=D0['local'].copy();d['local']=l
       gc=h.fk(l,d['world_transform']);w=gc[:,js[-1]];goal=w.copy();gg=T@np.linalg.inv(T[ft])@w[ft]
    phase=smooth((times-max(0,b-43))/min(40,b))*(smooth((end+37-times)/36) if end<N else 1)
    if version=='bridge':phase=bridge['phase']
    for j,nm in enumerate(h.names):
       if nm.startswith(side+'_') and any(f in nm for f in ('Thumb','Index','Mid','Ring','Pinky')):
          rr=l[:,j,:3,:3].copy();l[:,j,:3,:3]=rr@exp(logrot(rr.transpose(0,2,1)@(proto['fingers'][j] if version=='proto' else bridge['fingers'][:,j] if version=='bridge' else rr[ft]))*phase[:,None])
 goal[:,:3,3]+=phase[:,None]*(gg[:,:3,3]-w[:,:3,3]);goal[:,:3,:3]=w[:,:3,:3]@exp(logrot(w[:,:3,:3].transpose(0,2,1)@gg[:,:3,:3])*phase[:,None])
 rr=R0.transpose(0,2,1)@l[:,js,:3,:3];q0=np.c_[euler(rr[:,0],'XZY')[:,:2],logrot(rr[:,1]),euler(rr[:,2],'XYZ')[:,:2],euler(rr[:,3],'YXZ')]
 lo=np.array([-10,-24,-155,-155,-155,3,-81,-45,-21,-41])*D;hi=np.array([38,24,155,155,155,143,81,45,21,41])*D
 def rots(x):
    return np.stack((axis(0,x[:,0])@axis(2,x[:,1]),exp(x[:,2:5]),axis(0,x[:,5])@axis(1,x[:,6]),axis(1,x[:,7])@axis(0,x[:,8])@axis(2,x[:,9])),1)
 # Vectorized active-set Gauss-Newton. Remove outward-pointing components at active bounds.
 I=np.unique(np.r_[np.arange(0,N,step) if step==1 else np.arange(max(0,b-4),end,step),max(0,b-1),b,min(end,N-1),N-1]);Q=q0[I].copy();n=len(I);cap=89.4*D
 def fun(q):
    rs=rots(q);rot=P[I,:3,:3];p=P[I,:3,3];target=goal[I]
    for a,j in enumerate(js):
       p=p+(rot@l[I,j,:3,3,None])[:,:,0];rot=rot@R0[a]@rs[:,a]
    ang=np.linalg.norm(q[:,2:5],axis=1);sh=Rotation.from_matrix(rs[:,1]).as_quat();tw=np.abs((2*np.arctan2(sh[:,:3]@bone,sh[:,3])+np.pi)%(2*np.pi)-np.pi)
    return np.c_[p-target[:,:3,3],.065*(rot-target[:,:3,:3]).reshape(n,9),np.maximum(tw-cap,0)*.42,np.maximum(ang-154.8*D,0)*.42,np.maximum(np.linalg.norm(q[:,:2],axis=1)-42.8*D,0)*.42]
 eye=np.eye(10);best=np.full(n,np.inf);outq=Q.copy()
 for s in ((0,1,2) if len(stage)==1 else (0,1)):
    q=np.clip(Q.copy(),lo,hi)
    if s and len(stage)==1:q[:,6]=(-.9 if s==1 else .9)
    if s and len(stage)>1:q[:]=q0[b if version in ('proto','bridge') else ft]
    for it in range(80):
       f=fun(q);J=np.stack([(fun(q+eye[j]*.00004)-f)/.00004 for j in range(10)],2);jt=J.transpose(0,2,1);grad=(jt@f[:,:,None])[:,:,0];H=jt@J+eye*.000012;blocked=((q<lo+.0001)&(grad>0))|((q>hi-.0001)&(grad<0))
       H*=~(blocked[:,:,None]|blocked[:,None,:]);H+=eye*blocked[:,None,:];s0=np.linalg.solve(H,(-grad*(~blocked))[:,:,None])[:,:,0];s0=s0/np.maximum(1,abs(s0).max(1)/.16)[:,None]
       ini=(f*f).sum(1);bestq=q.copy();cost=ini
       for scale in (1,.4,.13):
          cand=np.clip(q+s0*scale,lo,hi);new=(fun(cand)**2).sum(1);ok=new<cost;bestq[ok]=cand[ok];cost=np.minimum(cost,new)
       q=bestq
    f=fun(q);val=(f*f).sum(1);
    if len(stage)>1:val+=.00000012*((q-q0[b if version in ('proto','bridge') else ft])**2).sum(1)
    ok=val<best;outq[ok]=q[ok];best[ok]=val[ok]
 err=fun(outq);inside=(I>=b)&(I<end);print(angle,'at grasp / max / p95 residual mm:',(np.linalg.norm(err[:,:12],axis=1)[I==b]*1e3).round(1),(np.sqrt(best[inside]).max()*1000).round(1),round(float(np.percentile(np.sqrt(best[inside]),95))*1000,1),flush=True)
 dest=out/('reach'+str(angle))/'final'/k;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'reach.npz',i=I,q=outq,err=err,goal=goal)
 if step==1:
    for a,j in enumerate(js):l[:,j,:3,:3]=R0[a]@rots(outq)[:,a]
    if len(stage)>1 and version=='bridge':
       l[phase<.000001]=D0['local'][phase<.000001]
    from polish import restore
    from joints import measure
    from joint_axes import evaluate
    t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,l,t);ax=evaluate(h,l);restore(h,l,side,{i for i,v in enumerate(sc) if (v>h.cap[i]+.03).any()}|{h.idx(n) for n,x in ax.items() if x['max_excess_deg']>.08})
    np.savez_compressed(dest/'worker.npz',**d);write(dest/'source.json',{**m,'worker':str(src/'final'/k/'worker.npz')})
if __name__=='__main__':
 with threadpool_limits(1):solve(*sys.argv[2:6],int(sys.argv[6]))
