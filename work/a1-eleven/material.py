"""Select an exposed grasp on the actual material mesh, and replay one continuous hand-object transform."""
from solver import schedule
from fit_surface import *
import inspect,textwrap
env=dict(Geometry.get.__globals__);code=textwrap.dedent(inspect.getsource(Geometry.get)).split('o3.t.geometry.RaycastingScene')[0];exec(code[:code.rfind('scene')]+'return verts,T\n',env)

def rot_interpolate(old,target,w):
 return old@Rotation.from_rotvec(Rotation.from_matrix(old.transpose(0,2,1)@target).as_rotvec()*w[:,None]).as_matrix()
def solve(k):
 r=next(r for r in rows if r['key']==k);v=r['recorded_view'];m=r['config']['views'][v]['input'];src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';z=dict(np.load(src));cfg=read(src.with_name('config.json'));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);n=len(x);geo=Geometry(run,dict(m,key=k));cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz');opts=read(root/'options.json')
 shell=shell_geometry(m) if r['cat']=='关节机构操作' else None;rs=[];sv={};rng=np.random.default_rng(7663)
 for s in 'LR':
    sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);wr,sh,el=[names.index(s+'_'+t) for t in ('Hand','Upperarm','Forearm')];wrist=g[:,wr].copy();mask_all=np.zeros(n);tri=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[0,2]]]),axis=1),axis=0)
    js=[names.index(s+'_'+d+str(i)) for d in ('Thumb','Index','Mid','Ring','Pinky') for i in (1,2,3)]
    for j,e in enumerate(cfg['interaction_windows']):
        if e['side'][0].upper()!=s or j not in opts.get('events',[0,1,2]):continue
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));ids=np.unique(np.linspace(a,b-1,8).astype(int));mid=ids[len(ids)//2]
        V,T=env['get'](geo,e)
        if V is None:continue
        V=V.reshape(-1,3);sc=objtree(V,np.arange(len(V)).reshape(-1,3));inv=np.linalg.inv(T)
        TC=cam['T_camera_cv_from_world'][ids]@T[ids];K=cam['K_fx_fy_cx_cy'][ids];verts=np.unique(V.round(6),axis=0)
        cf=(verts.min(0)+verts.max(0))*.5
        tr=V.reshape(-1,3,3);norm=np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0]);sizes=np.linalg.norm(norm,axis=1);use=sizes>1e-9;tr=tr[use];sizes=sizes[use];norm=unit(norm[use]);order=np.argsort(-sizes);axes=[]
        for i in order:
            if all(abs(t@norm[i])<.12 for t in axes):axes.append(norm[i])
            if len(axes)==3:break
        if len(axes)<2:axes=list(np.linalg.svd(verts-cf,full_matrices=False)[2])
        A=np.stack((axes[0],unit(np.cross(axes[0],axes[1])),unit(np.cross(np.cross(axes[0],axes[1]),axes[0]))))
        vv=verts@A.T;center=((vv.max(0)+vv.min(0))*.5)@A
        cc=np.linspace(.1,.9,8);points=[]
        for _ in range(80):
            tri=tr[rng.choice(len(tr),p=sizes/sizes.sum())];l,h=sorted(rng.random(2));points.append(l*tri[0]+(h-l)*tri[1]+(1-h)*tri[2])
        sample=np.unique(np.r_[ids, np.arange(a,b,max(1,(b-a)//10))]).astype(int);l1=np.linalg.norm(g[ids,sh,:3,3]-g[ids,el,:3,3],axis=1);l2=np.linalg.norm(g[ids,wr,:3,3]-g[ids,el,:3,3],axis=1)
        candidates=[];posidx,pads=sample_skin(sk);posidx=posidx[::3];pads=[np.flatnonzero(np.isin(posidx,t)) for t in sk.tip]
        for f in sample:
            full=sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3];p=full[posidx];w0=inv[f]@g[f,wr];d0=sc.compute_distance(tensor(p),nthreads=1).numpy()
            p0=p[np.argsort(d0)[:9]].mean(0);near=sc.compute_closest_points(tensor(p0[None]),nthreads=1);p0=near['points'].numpy()[0];out=unit(w0[:3,3]-p0)
            for axis in A:
                angles=[0,90,-90,180] if 'teabox' in k else [0,50,-50,95,-95,150,-150,180]
                for deg in angles:
                    Q=Rotation.from_rotvec(axis*np.deg2rad(deg)).as_matrix()
                    anchors=[center+Q@(p0-center)]
                    if 'teabox' not in k:anchors+=points
                    anchors=np.asarray(anchors)
                    pnew=(p-p0)@Q.T+anchors[:,None]
                    d=sc.compute_distance(tensor(pnew),nthreads=1).numpy()*1000
                    tipgap=np.stack([d[:,t].min(1) for t in pads],1);best2=np.sort(tipgap,axis=1)[:,1];deep=(d*sc.compute_occupancy(tensor(pnew),nthreads=1,nsamples=1).numpy()).max(1)
                    hand=(w0[:3,3]-p0)@Q.T+anchors
                    world=np.einsum('fij,nj->nfi',T[ids,:3,:3],hand)+T[ids,:3,3][None]
                    over=(np.linalg.norm(world-g[ids,sh,:3,3][None],axis=2)-l1-l2).clip(0)*1000
                    c=np.stack([pnew[:,t].mean(1) for t in pads]+[hand],axis=1)
                    cv=np.einsum('fij,nkj->nfki',TC[:,:3,:3],c)+TC[None,:,None,:3,3];uv=cv[:,:,:,:2]/cv[:,:,:,2:]*K[None,:,None,:2]+K[None,:,None,2:]
                    margin=np.maximum(18-uv,uv-[622,342]).max(3).clip(0)
                    cost=14*deep**2+15*(best2-2).clip(0)**2+6*(d.min(1)-1).clip(0)**2+40*over.max(1)**2+.004*(np.linalg.norm(anchors-p0,axis=1)*1000)**2
                    if 'teabox' in k:cost+=5*(tipgap[:,0]-2).clip(0)**2
                    cost+=.35*np.percentile(np.sort(margin[:,:,:5],axis=2)[:,:,2],90,axis=1)**2+.045*np.percentile(margin[:,:,5],85,axis=1)**2+.0008*deg**2
                    for h in np.argsort(cost)[:min(len(cost),3)]:
                        w=w0.copy();w[:3,:3]=Q@w0[:3,:3];w[:3,3]=hand[h]
                        candidates.append((cost[h],f,w,(full-p0)@Q.T+anchors[h]))
        shortlist=sorted(candidates,key=lambda it:it[0])[:100];best=None
        for score,f,w,cloud in shortlist:
            hits=raycross(sc,cloud,edges);score+=min(hits,90)*190
            if shell:
                for frame in ids:
                    H=shell[1][frame]@T[frame];p=cloud@H[:3,:3].T+H[:3,3];sd=shell[0].compute_distance(tensor(p[::5]),nthreads=1).numpy()
                    if sd.min()<.015:score+=min(90,raycross(shell[0],p,edges))*120
            if best is None or score<best[0]:best=score,f,w
        score,f,w=best
        target=T@w;weight=schedule(n,a,b)
        # SLERP against the nearest interval endpoint pose outside the manipulated window.
        ext=np.arange(n).clip(a,b-1);target=target[ext];wrist[:,:3,3]+=(target[:,:3,3]-g[:,wr,:3,3])*weight[:,None]
        wrist[:,:3,:3]=rot_interpolate(wrist[:,:3,:3],target[:,:3,:3],weight)
        for jj in js:x[:,jj,:3,:3]=rot_interpolate(x[:,jj,:3,:3],np.broadcast_to(z['local'][f,jj,:3,:3],(n,3,3)),weight)
        rs.append(dict(side=s,event=j,donor=int(f),object_from_wrist=w.tolist(),symmetry_axes=A.tolist(),interval=[a,b],score=float(score)));mask_all=np.maximum(mask_all,weight)
    reach(x,g,s,wrist[:,:3,3]-g[:,wr,:3,3],wrist[:,:3,:3]);sv[s+'_wrist']=wrist
 write_task(r,src,cfg,z,x,np.load(m['worker'])['local'],rs,sv)
for k in jobs:solve(k)
