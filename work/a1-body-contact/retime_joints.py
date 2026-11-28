"""Regularize a solved limb in its native joint space while holding the original world-space contact."""
import sys
from body import *
from scipy.spatial.transform import Rotation
from scipy.sparse.linalg import lsmr
from scipy import sparse
from validate import check

def refine(k, source, attempt):
    src=root/'candidates'/str(source)/k
    dst=root/'candidates'/str(attempt)/k
    d=dict(np.load(src/'worker.npz'))
    orig=dict(np.load(reg/k/'worker.npz'))
    g=h.fk(d['local'],d['world_transform']);ref=h.fk(orig['local'],orig['world_transform'])
    l=d['local'];n=len(l);skeleton=read(reg/k/'config.json')
    for s in 'LR':
        ix,fw=arm(h,l,g,s);q=params(h,l,ix);seed=q.copy()
        hold=np.zeros(n,bool)
        for b,e in skeleton['idle_arm_solution']['sides'][s]['contacts']:hold[b:e]=True
        if not hold.any():continue
        target=ref[:,ix[-1]];eye=np.eye(10);nr=n*10
        axis=h.rest[ix[2],:3,3].copy();axis/=np.linalg.norm(axis)
        def constraints(x):
            pos,rot,_=fw(x)
            rr=mats(x);ang=Rotation.from_matrix(rr.reshape(-1,3,3)).magnitude().reshape(n,4); quat=Rotation.from_rotvec(x[:,2:5]).as_quat();tw=2*np.arctan2(quat[:,:3]@axis,quat[:,3]);
            return np.column_stack(((pos-target[:,:3,3])*7,(rot-target[:,:3,:3]).reshape(n,9)*.65,np.maximum(ang-np.deg2rad(h.cap[ix,0]-.12),0)*8,np.maximum(np.abs(tw)-1.563,0)*8))
        def rots(x):
            return mats(x)
        # Local rotation residual vectors, converted to a hinge loss above each joint's speed ceiling.
        def delta(a,b):return Rotation.from_matrix((a.swapaxes(-1,-2)@b).reshape(-1,3,3)).as_rotvec().reshape(len(a),len(ix),3)
        def block(jac, offset):
            t,nrrow,nc=jac.shape
            ii,jj=np.indices((nrrow,nc));steps=np.arange(t)[:,None,None]
            return sparse.coo_matrix((jac.ravel(),(np.broadcast_to(steps*nrrow+ii,jac.shape).ravel(),np.broadcast_to((steps+offset)*10+jj,jac.shape).ravel())),shape=(t*nrrow,nr)).tocsr()
        for it in range(85):
            R=rots(q);C=constraints(q);m=hold[:,None]
            W=np.broadcast_to(np.where(m,16.,.01),C.shape).copy();W[:,12:]=16.
            cj=np.stack([(constraints(q+dq*1e-5)-C)/1e-5 for dq in eye],-1)
            jac=[block(cj*W[:,:,None],0),sparse.eye(nr,format='csr')*.9]
            res=[(C*W).ravel(),((q-seed)*.9).ravel()]
            dr=[rots(q+e*1e-5) for e in eye]
            for lag,col in [(1,1),(15,2)]:
                v=delta(R[:-lag],R[lag:]);norm=np.linalg.norm(v,axis=-1)
                direction=v/np.maximum(norm[:,:,None],1e-12)
                err=norm-np.deg2rad(h.cap[ix,col]-.65)
                weight=26 if lag==1 else 22
                scale=weight*(err>0)
                j1=np.stack([((delta(rr[:-lag],R[lag:])-v)*direction).sum(-1)/1e-5 for rr in dr],-1)
                j2=np.stack([((delta(R[:-lag],rr[lag:])-v)*direction).sum(-1)/1e-5 for rr in dr],-1)
                jac.append(block(j1*scale[:,:,None],0)+block(j2*scale[:,:,None],lag));res.append(np.maximum(err,0).ravel()*weight)
            J=sparse.vstack(jac); residual=np.concatenate(res)
            change=lsmr(J,-residual,damp=.5,maxiter=400,atol=1e-7,btol=1e-7)[0].reshape(n,10)
            fixed=((q<=lo+.0001)&(change<0))|((q>=hi-.0001)&(change>0))
            if fixed.any():
                keep=(~fixed).ravel(); sub=J[:,keep]; change.fill(0)
                change.ravel()[keep]=lsmr(sub,-residual,damp=.5,maxiter=300,atol=1e-7,btol=1e-7)[0]
            q=np.clip(q+.7*change/np.maximum(1,np.abs(change).max()/.035),lo,hi)
            if abs(change).max()<.00004:break
        l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d)
    solver=read(src/'solver.json');solver['joint_refinement']=dict(source=source,steps=it+1,method='sequence-constrained contact and native angular velocity refinement')
    write(dst/'solver.json',solver);inspect(k,dst/'worker.npz','audits/'+str(attempt));check(k,dst,attempt)
if __name__=='__main__':refine(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
