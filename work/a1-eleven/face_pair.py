"""Assign opposing native finger pads to two distinct measured surfaces of the moving frame."""
from fit_surface import *
from solver import schedule
def blend(A,B,w):
    Q=Rotation.from_matrix(A.transpose(0,2,1)@B).as_rotvec()
    return A@Rotation.from_rotvec(w[:,None]*Q).as_matrix()
for k in jobs:
    row=next(r for r in rows if r['key']==k);v=row['recorded_view'];m=row['config']['views'][v]['input'];base=run/read(root/'keys.json')[k];src=base/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform'])
    e=cfg['interaction_windows'][0];a=e['start'];b=e['end_exclusive'];s=e['side'][0].upper();sh,el,wr=[names.index(s+'_'+j) for j in ('Upperarm','Forearm','Hand')];sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);sc,inv=surface(Geometry(run,dict(m,key=k)),e);T=np.linalg.inv(inv)
    tri=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[0,2]]]),axis=1),axis=0);cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz')
    data=np.load(base/(k+'.whole-door.npy'));opt=read(root/'options.json');sample=opt['donor'];fr=np.unique(np.r_[np.linspace(a,b-1,8).astype(int),np.arange(b-20,b,2)])
    points=sk.points(g[sample])*.001@inv[sample,:3,:3].T+inv[sample,:3,3];dist=sc.compute_distance(tensor(points),nthreads=1).numpy();nearest=[ix[np.argmin(dist[ix])] for ix in sk.tip];s0=points[nearest[0]]
    view=cam['T_camera_cv_from_world'][fr]@T[fr];K=cam['K_fx_fy_cx_cy'][fr];H=inv[sample]@g[sample,wr];house,Hinv=shell_geometry(m);proposals=[]
    length=np.linalg.norm(g[fr,el,:3,3]-g[fr,sh,:3,3],axis=1)+np.linalg.norm(g[fr,el,:3,3]-g[fr,wr,:3,3],axis=1)
    shift=np.array(opt.get('shift',[0.,0.,0.]));faces=data[:,:3];dirs=data[:,3:6];width=data[:,6]
    moving=inv[a]@T;M=moving[np.argmax(Rotation.from_matrix(moving[:,:3,:3]).magnitude())];axis=unit(Rotation.from_matrix(M[:3,:3]).as_rotvec());hinge=np.linalg.lstsq(np.vstack([np.eye(3)-M[:3,:3],axis]),np.r_[M[:3,3],0.],rcond=None)[0]
    lever=np.linalg.norm(np.cross(faces-hinge,axis),axis=1)
    for digit in (1,2):
        v0=points[nearest[digit]]-s0;ap=np.linalg.norm(v0);source_mid=s0+.5*v0
        candidates=np.flatnonzero((abs(width+.002-ap)<.012)&(lever>.09))
        if not len(candidates):continue
        order=np.argsort(np.linalg.norm(faces[candidates]-source_mid,axis=1)+1.7*abs(width[candidates]+.002-ap))
        # Keep distinct material patches in the search rather than duplicate vertices.
        picked=[]
        for i in candidates[order]:
            if any(np.linalg.norm(faces[i]-faces[n])<.009 and abs(dirs[i]@dirs[n])>.96 for n in picked):continue
            picked.append(i)
            if len(picked)>=40:break
        for i in picked:
            for sign in (-1,1):
                u=dirs[i]*sign;Q0=turn(unit(v0)[None],u[None])[0]
                for angle in range(-165,181,15):
                    Q=Rotation.from_rotvec(u*np.deg2rad(angle)).as_matrix()@Q0;ca=faces[i]
                    w=(H[:3,3]-source_mid)@Q.T+ca;world=T[fr,:3,:3]@w+T[fr,:3,3];reach_error=(np.linalg.norm(world-g[fr,sh,:3,3]-shift,axis=1)-length+.014).clip(0)*1000
                    xy=view[:,:3,:3]@w+view[:,:3,3];uv=xy[:,:2]/xy[:,2:]*K[:,:2]+K[:,2:]
                    miss=np.maximum([8,8]-uv,uv-[632,352]).max(1).clip(0)
                    tr=(points[::6]-source_mid)@Q.T+ca;sd=sc.compute_signed_distance(tensor(tr),nthreads=1,nsamples=3).numpy()*1000
                    loss=16*reach_error.max()**2+16*((-sd.min()-1).clip(0))**2+32*((width[i]+.002-ap)*1000)**2+.13*np.mean(miss**2)+.012*np.linalg.norm((ca-source_mid)*1000)**2+.0008*angle**2
                    proposals.append((loss,digit,i,Q,source_mid,w))
    if not proposals:raise ValueError('No width-matched exposed contact pair on the free half of the door')
    best=None
    for loss,digit,i,Q,sm,w in sorted(proposals,key=lambda t:t[0])[:250]:
        if best is not None and loss>best[0]:break
        P=(points-sm)@Q.T+faces[i];loss+=min(150,raycross(sc,P,edges))*170
        for f in fr[::4]:
            A=Hinv[f]@T[f];loss+=min(100,raycross(house,P@A[:3,:3].T+A[:3,3],edges))*120
        if best is None or loss<best[0]:best=(loss,digit,i,Q,sm,w)
    loss,digit,i,Q,sm,pos=best;N=H.copy();N[:3,:3]=Q@H[:3,:3];N[:3,3]=pos;idx=np.arange(len(x)).clip(a,b-1);goal=T[idx]@N
    u=np.clip(np.arange(len(x))/max(1,a-1),0,1);weight=u**3*(10+u*(-15+6*u))
    ro=np.flatnonzero(prior['parents']<0)[0];x[:,ro,:3,3]+=np.linalg.solve(z['world_transform'][:3,:3],shift)
    shifted=fk(x,prior['parents'],z['world_transform']);newpos=goal[:,:3,3]*weight[:,None]+g[:,wr,:3,3]*(1-weight[:,None])
    O=blend(g[:,wr,:3,:3],goal[:,:3,:3],weight);reach(x,shifted,s,newpos-shifted[:,wr,:3,3],O)
    for d in ('Thumb','Index','Mid','Ring','Pinky'):
        for j in (1,2,3):
            h=names.index(s+'_'+d+str(j));old=x[:,h,:3,:3].copy();x[:,h,:3,:3]=blend(old,np.broadcast_to(old[sample],old.shape),weight)
    rec=dict(donor=sample,opposing_digit=digit,material_pair_centre=faces[i].tolist(),material_axis=dirs[i].tolist(),width_mm=float(1000*width[i]),distance_from_hinge_mm=float(1000*lever[i]),root_shift=shift.tolist(),object_from_wrist=N.tolist())
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[rec],dict(wrist_goal=goal,weight=weight))
