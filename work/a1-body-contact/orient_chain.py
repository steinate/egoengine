"""Distribute grasp rotation across shoulder, elbow and wrist, followed by bounded scapular glide."""
from scapula import *
from bounded_refit import project
from scipy.spatial.transform import Rotation as R
def orient(k,source,number):
    src=root/'candidates'/str(source)/k;dst=root/'candidates'/str(number)/k
    d=dict(np.load(src/'worker.npz'));orig=dict(np.load(reg/k/'worker.npz'));l=d['local'];g,g0=[h.fk(x['local'],x['world_transform']) for x in (d,orig)]
    cfg=read(reg/k/'config.json');n=len(g)
    for s in 'LR':
        ix,fw=arm(h,l,g,s);q=params(h,l,ix);seed=q.copy();goal=g0[:,ix[-1]];t=np.arange(n);w=np.zeros(n)
        for b,z in cfg['idle_arm_solution']['sides'][s]['contacts']:w=np.maximum(w,np.clip(np.minimum(t-b+35,z+34-t)/35,0,1))
        if not w.any():continue
        def cost(x):
            p,r,_=fw(x)
            return np.concatenate([(r-goal[:,:3,:3]).reshape(n,-1)*30,(p-goal[:,:3,3])*38,(x-seed)*1.8],1)
        eye=np.eye(10)
        for _ in range(65):
            res=cost(q);J=np.stack([(cost(q+e*1e-5)-res)/1e-5 for e in eye],-1);jt=J.swapaxes(1,2);grad=(jt@res[...,None])[:,:,0];fixed=((q<=lo+.001)&(grad>0))|((q>=hi-.001)&(grad<0))
            aa=R.from_matrix(mats(q)[:,0]).magnitude();fixed[:,:2]|=(aa>np.deg2rad(42.8))[:,None]&(q[:,:2]*grad[:,:2]<0)
            J*=~fixed[:,None];jt=J.swapaxes(1,2);step=np.linalg.solve(jt@J+eye*1.5,-jt@res[...,None])[...,0]
            q=project(q+step*np.minimum(1,.024/np.maximum(1e-12,np.abs(step).max(1)))[:,None],h,ix)
        correction=gaussian_filter1d(q-seed,3,axis=0);q=project(seed+correction*(w*w*(3-2*w))[:,None],h,ix)
        l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),arm_orientation_source=source));fit(k,number,number+1)
if __name__=='__main__':orient(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
