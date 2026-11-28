"""Preserve hand targets while keeping each native arm inside its bind-angle and twist limits."""
from body import *
from scipy.spatial.transform import Rotation as Rot
from validate import check
def project(q,h,ix):
    q=np.clip(q,lo,hi)
    for j,cols in [(0,slice(0,2)),(1,slice(2,5)),(3,slice(7,10))]:
        angle=Rot.from_matrix(mats(q)[:,j]).magnitude()
        q[:,cols]*=np.minimum(1,np.deg2rad(h.cap[ix[j],0]-.08)/np.maximum(angle,1e-9))[:,None]
    axis=h.rest[ix[2],:3,3].copy();axis/=np.linalg.norm(axis)
    u=Rot.from_rotvec(q[:,2:5])
    quat=u.as_quat();tw=2*np.arctan2(quat[:,:3]@axis,quat[:,3])
    correction=np.clip(tw,-1.561,1.561)-tw
    q[:,2:5]=(u*Rot.from_rotvec(correction[:,None]*axis)).as_rotvec()
    return q
def refit(k,source,number):
    src=root/'candidates'/str(source)/k;dst=root/'candidates'/str(number)/k
    d=dict(np.load(src/'worker.npz'));orig=dict(np.load(reg/k/'worker.npz'));l=d['local']
    g=h.fk(l,d['world_transform']);ref=h.fk(orig['local'],orig['world_transform']);cfg=read(reg/k/'config.json')
    for s in 'LR':
        ix,fw=arm(h,l,g,s);q=params(h,l,ix);seed=q.copy()
        hold=np.zeros(len(q),bool)
        for b,e in cfg['idle_arm_solution']['sides'][s]['contacts']:hold[b:e]=1
        goal=np.where(hold[:,None,None],ref[:,ix[-1]],g[:,ix[-1]])
        q=project(q,h,ix)
        def residual(q):
            p,r,_=fw(q)
            return np.c_[(p-goal[:,:3,3])*80,(r-goal[:,:3,:3]).reshape(len(q),9)*5,(q-seed)*.6]
        eye=np.eye(10)
        for _ in range(70):
            v=residual(q);J=np.stack([(residual(q+a*1e-5)-v)/1e-5 for a in eye],-1)
            # Outward steps on constrained axes must leave the remaining joints free to recover the grasp.
            jt=J.swapaxes(1,2);grad=(jt@v[...,None])[...,0]
            mask=((q<=lo+.001)&(grad>0))|((q>=hi-.001)&(grad<0))
            prism=Rot.from_matrix(mats(q)[:,0]).magnitude()>np.deg2rad(42.85)
            mask[:,:2]|=prism[:,None]&(q[:,:2]*grad[:,:2]<0)
            J*=~mask[:,None,:];jt=J.swapaxes(1,2)
            dx=np.linalg.solve(jt@J+eye*.65,-jt@v[...,None])[...,0]
            q=project(q+dx*np.minimum(1,.025/np.maximum(np.abs(dx).max(1),1e-9))[:,None],h,ix)
        l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d)
    meta=read(src/'solver.json');meta['bounded_refit_source']=source;write(dst/'solver.json',meta)
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number)
if __name__=='__main__':refit(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
