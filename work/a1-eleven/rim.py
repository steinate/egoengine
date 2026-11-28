"""Refit a donor grip to a visible rim or box edge under the episode camera."""
from fit_surface import *
from solver import schedule
from scipy.spatial.transform import Slerp

def blend(A,B,t):
    delta=Rotation.from_matrix(A.transpose(0,2,1)@B).as_rotvec()
    return A@Rotation.from_rotvec(delta*t[:,None]).as_matrix()

def fit(k):
    row=next(r for r in rows if r['key']==k)
    mode=row['recorded_view'];meta=row['config']['views'][mode]['input']
    parent=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz'
    opt=read(root/'options.json');z=dict(np.load(parent));x=z['local'].copy()
    cfg=read(parent.with_name('config.json'));g=fk(x,prior['parents'],z['world_transform'])
    ev=cfg['interaction_windows'][0];a=ev.get('start',ev.get('begin'));b=ev.get('end_exclusive',ev.get('end'))
    side=ev['side'][0].upper();wrist,shoulder,elbow=[names.index(side+'_'+s) for s in ('Hand','Upperarm','Forearm')]
    sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side)
    geom=Geometry(run,dict(meta,key=k));sc,inv=surface(geom,ev);T=np.linalg.inv(inv)
    cam=np.load(run/'a1-camera-release/published'/k/mode/'extrinsics.npz')
    fr=np.unique(np.r_[np.linspace(a,b-1,13).astype(int),np.arange(a,min(a+64,b),7)])
    C=cam['T_camera_cv_from_world'][fr]@T[fr];K=cam['K_fx_fy_cx_cy'][fr]
    house=shell_geometry(meta) if 'microwave' in k else None
    face=np.load(run/'a1-slender-grip'/('skin-'+side+'.npz'))['tri']
    edges=np.unique(np.sort(np.concatenate([face[:,[0,1]],face[:,[1,2]],face[:,[0,2]]]),axis=1),axis=0)
    ids,pads=sample_skin(sk);ids=ids[::4];pads=[np.flatnonzero(np.isin(ids,t)) for t in sk.tip]
    length=np.linalg.norm(g[fr,wrist,:3,3]-g[fr,elbow,:3,3],axis=1)+np.linalg.norm(g[fr,elbow,:3,3]-g[fr,shoulder,:3,3],axis=1)
    docs=[];finger_joints=[names.index(side+'_'+d+str(i)) for d in ('Index','Mid','Ring','Pinky','Thumb') for i in (1,2,3)]
    for f in fr[::2]:
        H=inv[f]@g[f,wrist];cloud=sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3]
        closest=sc.compute_closest_points(tensor(cloud),nthreads=1)
        gaps=np.linalg.norm(closest['points'].numpy()-cloud,axis=1)
        ii=np.array([t[np.argmin(gaps[t])] for t in sk.tip])
        other=ii[1:][np.argmin(gaps[ii[1:]])];anchor=closest['points'].numpy()[[ii[0],other]].mean(0)
        camera=cam['T_camera_cv_from_world'][f]@T[f];optical=camera[2,:3];right=camera[0,:3];up=inv[f,:3,2]
        normal=closest['primitive_normals'].numpy()[ii[0]];normal=unit(normal)
        plane_axis=unit(right-normal*(right@normal));vertical=unit(up-normal*(up@normal))
        directions=np.array([np.zeros(3)]+[d*dist for d in (vertical,plane_axis,normal) for dist in (-.065,-.030,-.004,.004,.030,.065)])
        for axis in (optical,up,normal,unit(cloud[ii[0]]-cloud[other])):
            for deg in range(-165,181,15):
                Q=Rotation.from_rotvec(axis*np.deg2rad(deg)).as_matrix()
                trial=(cloud[ids]-anchor)@Q.T+anchor+directions[:,None]
                distance=sc.compute_signed_distance(tensor(trial),nsamples=3,nthreads=1).numpy()*1000
                tip=np.stack([abs(distance[:,p]).min(1) for p in pads],1)
                wrist_at=(H[:3,3]-anchor)@Q.T+anchor+directions
                world=np.einsum('fij,nj->nfi',T[fr,:3,:3],wrist_at)+T[fr,:3,3]
                excess=(np.linalg.norm(world-g[fr,shoulder,:3,3],axis=2)-length+.002).clip(0)*1000
                pts=np.stack([trial[:,p].mean(1) for p in pads]+[wrist_at],1)
                cv=np.einsum('fij,nkj->nfki',C[:,:3,:3],pts)+C[None,:,None,:3,3]
                uv=cv[:,:,:,:2]/cv[:,:,:,2:]*K[None,:,None,:2]+K[None,:,None,2:]
                miss=np.maximum([12,12]-uv,uv-[627,347]).max(3).clip(0)
                loss=20*np.square((-distance.min(1)-1).clip(0))+18*np.square((tip[:,0]-3).clip(0))+18*np.square((tip[:,1:].min(1)-3).clip(0))+30*excess.max(1)**2
                loss+=opt.get('view_weight',1.)*(.25*np.mean(np.sort(miss[:,:,:5],axis=2)[:,:,2]**2,1)+.16*np.mean(miss[:,:,5]**2,1))+.001*deg**2
                loss+=.001*(np.linalg.norm(directions,axis=1)*1000)**2
                for i in np.argsort(loss)[:2]:
                    N=H.copy();N[:3,:3]=Q@H[:3,:3];N[:3,3]=wrist_at[i]
                    docs.append((float(loss[i]),int(f),N,Q,anchor,directions[i],cloud))
    best=None
    for score,f,N,Q,anchor,delta,cloud in sorted(docs,key=lambda t:t[0])[:120]:
        q=(cloud-anchor)@Q.T+anchor+delta;score+=min(120,raycross(sc,q,edges))*220
        if house:
            for j in fr[::3]:
                H=house[1][j]@T[j];score+=min(60,raycross(house[0],q@H[:3,:3].T+H[:3,3],edges))*60
        if best is None or score<best[0]:best=score,f,N
    score,f,N=best;n=len(x);idx=np.arange(n).clip(a,b-1);w=schedule(n,a,b)
    goal=T[idx]@N;W=g[:,wrist];O=blend(W[:,:3,:3],goal[:,:3,:3],w);dp=(goal[:,:3,3]-W[:,:3,3])*w[:,None]
    for i in finger_joints:x[:,i,:3,:3]=blend(x[:,i,:3,:3],np.broadcast_to(x[f,i,:3,:3],x[:,i,:3,:3].shape),w)
    reach(x,g,side,dp,O)
    recipe=dict(event=0,side=side,source_frame=f,object_from_wrist=N.tolist(),surface_loss=float(score),original_interval=[a,b])
    write_task(row,parent,cfg,z,x,np.load(meta['worker'])['local'],[recipe],dict(offset=dp,rotation=O))
for key in jobs:fit(key)
