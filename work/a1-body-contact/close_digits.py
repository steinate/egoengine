"""Fit the native finger flexion and abduction to nearest surfaces of the animated target during each hold."""
from grasp_check import *
from scipy.ndimage import gaussian_filter1d
from replan import euler, finger
from scipy.spatial.transform import Rotation as R
from validate import check
from joints import geo
from contact import skin_points

def correct(k,number):
    src=root/'final'/k;dst=root/'digit-fits'/str(number)/k
    cfg=read(src/'source-config.json');d=dict(np.load(src/'worker.npz'));l=d['local'];g=h.fk(l,d['world_transform']);n=len(l)
    m=dict(cfg['views'][cfg['default_view']]['input'],key=k);geom=Geometry(run,m)
    if number==73:
        d=dict(np.load(root/'digit-fits/71'/k/'worker.npz'));l=d['local'];g=h.fk(l,d['world_transform'])
    changed=[]
    for event,old in zip(cfg['interaction_windows'],read(src/'grasp.json')['events']):
        if old['two_p95_mm']<=8 and old['near_p95_mm']<=6:continue
        b,z=old['begin'],old['end'];s=old['side'];sign=1 if s=='R' else -1
        if 'vertex' in event:
            stage=Usd.Stage.Open(read(Path(m['layout'])/'fit.json')['source']);a=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
            T=np.repeat(np.eye(4)[None],n,axis=0);T[:,:3,3]=-np.array([a.Get(int(i)+1)[event['vertex']] for i in d['source_frame']])
            class MaterialPoint:
                def compute_closest_points(self,pts,nthreads=1):return {'points':o3.core.Tensor(np.zeros_like(pts.numpy()))}
            tree=MaterialPoint()
        else:tree,T=surface(geom,event)
        if tree is None:raise ValueError('non-rigid target')
        knots=np.unique(np.r_[np.arange(b,z,4),z-1]);inv=T[knots];forward=np.linalg.inv(inv)
        home=g[knots];skin=np.load(run/'a1-joint-replan'/('skin-'+s+'.npz'))
        for digit,name in enumerate(('Thumb','Index','Mid')):
            if 'vertex' in event and digit>1:continue
            joints=[h.idx(f'{s}_{name}{j}') for j in (1,2,3)]
            sel=np.flatnonzero(skin['dom']==joints[-1]);weights=skin['weight'][sel];ids=skin['ids'][sel];offset=skin['offset'][sel]
            # Aggregate exact skin influences per joint, then append each transformed finger link.
            N=len(knots);initial=g[knots,h.idx(s+'_Hand')];links=l[knots][:,joints,:,:];rests=h.rest[joints,:3,:3]
            qfull=np.stack([euler(rests[0].T@l[:,joints[0],:3,:3],'XYZ')[:,0],euler(rests[0].T@l[:,joints[0],:3,:3],'XYZ')[:,1],sign*euler(rests[0].T@l[:,joints[0],:3,:3],'XYZ')[:,2],sign*euler(rests[1].T@l[:,joints[1],:3,:3],'ZYX')[:,0],sign*euler(rests[2].T@l[:,joints[2],:3,:3],'ZYX')[:,0]],1)
            q=qfull[knots].copy();seed=q.copy()
            low=np.deg2rad([-55,-69,-55,-3,-3] if digit==0 else [-20,-.06,-4,-3,-3])
            high=np.deg2rad([55,69,82,100,82] if digit==0 else [20,.06,94,100,82])
            def matrices(x):
                return [R.from_euler('XYZ',x[:,:3]*[1,1,sign]).as_matrix(),R.from_rotvec(np.c_[x[:,3]*0,x[:,3]*0,sign*x[:,3]]).as_matrix(),R.from_rotvec(np.c_[x[:,4]*0,x[:,4]*0,sign*x[:,4]]).as_matrix()]
            def cloud(x):
                # Distal markers use their source local geometry in the terminal finger frame.
                pose=home[:,h.parents[joints[0]]].copy()
                for j,rot in enumerate(matrices(x)):
                    link=links[:,j].copy();link[:,:3,:3]=rests[j]@rot;pose=pose@link
                return local@pose[:,:3,:3].swapaxes(1,2)+pose[:,None,:3,3]
            base=skin_points(run,s,home,sel)
            G=home[:,joints[-1]];local=(base-G[:,None,:3,3])@G[:,:3,:3]
            eye=np.eye(5)
            for it in range(55):
                pts=cloud(q);X=pts@inv[:,:3,:3].swapaxes(1,2)+inv[:,None,:3,3]
                hit=tree.compute_closest_points(o3.core.Tensor(np.ascontiguousarray(X,'f')),nthreads=1)['points'].numpy()
                dr=X-hit;dist=np.linalg.norm(dr,axis=2);indices=dist.argmin(1);row=np.arange(N)
                shortest=dist[row,indices];target=(hit@forward[:,:3,:3].swapaxes(1,2)+forward[:,None,:3,3])[row,indices]
                diff=(pts[row,indices]-target)*1000;J=np.stack([1000*(cloud(q+v*1e-5)-pts)[row,indices]/1e-5 for v in eye],-1)
                J[shortest<.0012]=0;diff[shortest<.0012]=0
                Jt=J.swapaxes(1,2);grad=(Jt@diff[...,None])[...,0]+(q-seed)*.8
                J*=~(((q<=low+.00002)&(grad>0))|((q>=high-.00002)&(grad<0)))[:,None]
                jt=J.swapaxes(1,2);dx=np.linalg.solve(jt@J+eye*1.8,-jt@diff[...,None]-.8*(q-seed)[...,None])[...,0]
                q=np.clip(q+dx/np.maximum(1,abs(dx).max(1,keepdims=True)/.045),low,high)
            # Ease finger closure in before first support, and release after last support.
            fi=np.arange(n);ramp=np.clip(np.minimum(fi-b+24,z+23-fi)/24,0,1);ramp=ramp*ramp*(3-2*ramp)
            delta=np.stack([np.interp(fi,knots,v) for v in (q-seed).T],1)
            qfull+=gaussian_filter1d(delta,2,axis=0)*ramp[:,None]
            for j,rot in enumerate(matrices(np.clip(qfull,low,high))):l[:,joints[j],:3,:3]=rests[j]@rot
        changed.append((s,b,z))
    for s in 'LR':finger(h,l,s)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d)
    meta=read(src/'solver.json');meta['digit_closure']=changed;write(dst/'solver.json',meta)
    inspect(k,dst/'worker.npz','audits/'+str(number))
    check(k,dst,number);inspect_grasp(k,dst)
if __name__=='__main__':correct(sys.argv[1],int(sys.argv[2]))
