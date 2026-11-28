"""Split an exterior hand translation between bounded scapular glide and the native arm IK."""
from bounded_refit import *
from scipy.ndimage import gaussian_filter1d
from qualify_digit_fit import certify
from replan import finger
def solve(k,srcnum,num):
    src=root/'digit-fits'/str(srcnum)/k;dst=root/'candidates'/str(num)/k;base=root/'final'/k
    d=dict(np.load(src/'worker.npz'));ref=dict(np.load(base/'worker.npz'));l=d['local'];target=h.fk(l,d['world_transform']);orig=h.fk(ref['local'],ref['world_transform']);n=len(l)
    for s in 'LR':
        j=h.idx(s+'_Clavicle');dd=l[:,j,:3,3]-ref['local'][:,j,:3,3];move=dd*np.minimum(1,.02/np.maximum(np.linalg.norm(dd,axis=1),1e-9))[:,None]
        l[:,j,:3,3]=ref['local'][:,j,:3,3]+move
        for name in ['Upperarm','Forearm','Hand']:jj=h.idx(s+'_'+name);l[:,jj,:3,:3]=ref['local'][:,jj,:3,:3]
        G=h.fk(l,d['world_transform']);ix,fw=arm(h,l,G,s);q=params(h,l,ix);seed=q.copy();goal=target[:,ix[-1]]
        def fun(q):
            p,r,_=fw(q)
            return np.column_stack(((p-goal[:,:3,3])*480,(r-goal[:,:3,:3]).reshape(n,9)*19,(q-seed)*5))
        eye=np.eye(10)
        for _ in range(65):
            f=fun(q);J=np.stack([(fun(q+e*1e-5)-f)/1e-5 for e in eye],-1);jt=J.transpose(0,2,1);grad=(jt@f[...,None])[:,:,0]
            fixed=((q<=lo+.001)&(grad>0))|((q>=hi-.001)&(grad<0));J*=~fixed[:,None];jt=J.transpose(0,2,1)
            dx=np.linalg.solve(jt@J+eye*2,-jt@f[...,None])[:,:,0];q=project(q+np.clip(dx,-.02,.02),h,ix)
        # Small smooth corrections around the validated original branch avoid the long-lag drift of filtering the entire motion.
        q=project(seed+gaussian_filter1d(q-seed,2.8,axis=0),h,ix);l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q)
        finger(h,l,s)
    dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),glide_source=srcnum))
    inspect(k,dst/'worker.npz','audits/'+str(num));check(k,dst,num);certify(k,num,True)
if __name__=='__main__':solve(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
