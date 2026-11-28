"""Reach a surface-fitted wrist using the anatomical arm, with native limits and camera clearance."""
from bounded_refit import *
from qualify_digit_fit import certify
from grasp_check import inspect_grasp
from scipy.ndimage import gaussian_filter1d
from replan import temporal
def solve(k,source,number):
    parent=root/'final'/k
    src=root/'digit-fits'/str(source)/k if source else parent
    dst=root/'candidates'/str(number)/k
    d=dict(np.load(src/'worker.npz'));base=dict(np.load(parent/'worker.npz'))
    target=h.fk(d['local'],d['world_transform']);G=h.fk(base['local'],base['world_transform'])
    stance={90:[.04,.095,-.075],91:[-.035,.115,-.05],92:[.075,.13,-.055]}.get(number)
    if stance:
        for x in (d,base):x['world_transform'][:3,3]+=stance
        G=h.fk(base['local'],base['world_transform'])
    cfg=read(parent/'source-config.json');n=len(G);table_clear=number in (82,84)
    cam=None
    if k=='watering_plants_left_arm':cam=np.load(root/'review/eyes'/k/'extrinsics.npz')['T_world_from_camera_usd']
    for s in 'LR':
        if not cfg['idle_arm_solution']['sides'][s]['contacts']:continue
        ix,fw=arm(h,base['local'],G,s);l=d['local'];q=params(h,base['local'],ix);seed=q.copy()
        goal=target[:,ix[-1]];tt=np.arange(n);w=np.zeros(n)
        for b,z in cfg['idle_arm_solution']['sides'][s]['contacts']:w=np.maximum(w,np.clip(np.minimum(tt-b+30,z+29-tt)/30,0,1))
        # For the watering arc, also clear the eye during approach and retreat.
        if cam is not None:w=np.ones(n)
        cw=w*w*(3-2*w)
        if stance:cw[:]=1
        eqtop=None
        if table_clear:
            from inspect_pose import table
            eqtop=table(cfg['views'][cfg['default_view']]['input'])
        points=None
        if eqtop:
            from scipy import sparse
            M=sparse.load_npz(run/'a1-idle-review'/(s+'.npz'))
            orig=dict(np.load(reg/k/'worker.npz'));prior=h.fk(orig['local'],orig['world_transform'])
            eq,top=eqtop
            def gap(x):return np.maximum((x[:,:2]@eq[:,:2].T+eq[:,2]).max(1),x[:,2]-top)
            pts=[];limits=[]
            for i in range(n):
                cloud0=cloud(M,target[i]);ixmin=gap(cloud0).argmin()
                pts.append((cloud0[ixmin]-goal[i,:3,3])@goal[i,:3,:3]);limits.append(min(0,gap(cloud(M,prior[i])).min()))
            points=np.array(pts);floor=np.array(limits)
        eye=np.eye(10)
        def cost(x):
            p,r,bones=fw(x)
            vals=[(p-goal[:,:3,3])*(2200 if stance else 800),(r-goal[:,:3,:3]).reshape(n,9)*(135 if stance else 65),(x-seed)*2.5]
            if points is not None:
                v=(r@points[:,:,None])[:,:,0]+p;vals.append(np.minimum(0,gap(v)-floor-.002)[:,None]*1500)
            if cam is not None:
                cc=cam[:,:3,3]
                for bb,ee in [(bones[1],bones[2]),(bones[2],p)]:
                    line=ee-bb;t=np.clip(((cc-bb)*line).sum(1)/np.maximum((line*line).sum(1),1e-8),0,1)
                    dist=np.linalg.norm(bb+t[:,None]*line-cc,axis=1)
                    vals.append(np.minimum(0,dist-(.10 if stance else .13))[:,None]*800)
            return np.concatenate(vals,axis=1)
        for _ in range(95):
            res=cost(q);J=np.stack([(cost(q+e*1e-5)-res)/1e-5 for e in eye],-1);jt=J.transpose(0,2,1)
            grad=(jt@res[...,None])[:,:,0];mask=((q<=lo+.0003)&(grad>0))|((q>=hi-.0003)&(grad<0))
            J*=~mask[:,None];jt=J.transpose(0,2,1);dx=np.linalg.solve(jt@J+eye*6,-jt@res[...,None])[:,:,0]
            q=project(q+dx*np.minimum(1,.035/np.maximum(np.abs(dx).max(1),1e-8))[:,None],h,ix)
        q=project(seed+gaussian_filter1d(q-seed,1.6,axis=0)*cw[:,None],h,ix)
        for i,(a,b) in enumerate([(0,2),(2,5),(5,7),(7,10)]):
            def make(xs):
                qq=q.copy();qq[:,a:b]=xs;return mats(qq)[:,i]
            q[:,a:b]=temporal(q[:,a:b],make,h.cap[ix[i],1]-.1,h.cap[ix[i],2]-.3)
        l[:,ix,:3,3]=base['local'][:,ix,:3,3];l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d)
    write(dst/'solver.json',dict(read(src/'solver.json'),chain_refit=source,camera_capsule_radius=((.10 if stance else .13) if cam is not None else None),stance_adjustment_m=stance))
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number);inspect_grasp(k,dst);certify(k,number,True)
if __name__=='__main__':solve(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
