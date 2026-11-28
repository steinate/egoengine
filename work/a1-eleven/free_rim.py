"""Fit an exterior thumb/finger pinch to the returned flange at the free edge of the door."""
from fit_surface import *
from scipy.spatial.transform import Rotation as Rot

def smoothstep(u):
    u=np.clip(u,0,1)
    return u**3*(10+u*(6*u-15))

def sample_directions(n):
    j=np.arange(n)+.5
    z=1.-2*j/n
    phase=np.pi*(3.-np.sqrt(5.))*j
    return np.stack((np.sqrt(1-z*z)*np.cos(phase),np.sqrt(1-z*z)*np.sin(phase),z),1)

def solve(k):
    row=next(r for r in rows if r['key']==k)
    view=row['recorded_view'];meta=row['config']['views'][view]['input']
    base=run/read(root/'keys.json')[k];src=base/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'))
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform'])
    e=cfg['interaction_windows'][0];a,b=e['start'],e['end_exclusive'];opt=read(root/'options.json')
    frm=np.load(base/'authored-frame.npz');A=frm['basis'];h=frm['hinge'];T=frm['target_to_world'];inv=np.linalg.inv(T)
    sc,_=surface(Geometry(run,dict(meta,key=k)),e);shell,SH=shell_geometry(meta)
    reg=np.array(frm['mesh_names'])=='door_frame_8'
    tri=((frm['triangles_m'][reg]-h)@A.T)*1000
    axis=[np.unique(np.round(tri[:,:,i].ravel(),2)) for i in range(3)]
    # The two outermost radial levels form the free flange. The window recess is deeper.
    low,outer=axis[0][-2:];back,front=axis[1][-2:];top=axis[2][-1]
    assert 3<outer-low<8 and 7<front-back<12,(axis,low,outer,back,front)
    sk=Skin(run/'a1-slender-grip/skin-L.npz',prior,'L');sample_ids=np.unique(np.r_[np.arange(0,len(sk.coef),9),np.concatenate([p[::8] for p in sk.tip])])
    faces=np.load(run/'a1-slender-grip/skin-L.npz')['tri']
    edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[0,2]],faces[:,[1,2]]]),axis=1),axis=0)
    wr,el,sh=[names.index('L_'+q) for q in ('Hand','Forearm','Upperarm')]
    camera=np.load(run/'a1-camera-release/published'/k/view/'extrinsics.npz')
    fr=np.unique(np.r_[a,138,np.arange(225,b,3),b-1]);cam=camera['T_camera_cv_from_world'][fr]@T[fr];K=camera['K_fx_fy_cx_cy'][fr]
    length=np.linalg.norm(g[fr,wr,:3,3]-g[fr,el,:3,3],axis=1)+np.linalg.norm(g[fr,el,:3,3]-g[fr,sh,:3,3],axis=1)
    donors=opt.get('donors',[108,190]);radials=sample_directions(320);pool=[]
    mats={};clouds={}
    for f in donors:
        hand=sk.points(g[f])*.001;w0=inv[f]@g[f,wr];cloud=(hand-g[f,wr,:3,3])@g[f,wr,:3,:3]*1000
        clouds[f]=cloud
        # Build a hand-to-metric-frame rotation in a right-handed basis, including any reflection in A explicitly.
        for j in range(1,4):
            for thumb_front in (True,False):
                jf,jb=(0,j) if thumb_front else (j,0);pF,pB=cloud[sk.tip[jf]],cloud[sk.tip[jb]]
                lo=(pF@radials.T).min(0);hi=(pB@radials.T).max(0);gap=lo-hi
                for q in np.flatnonzero((gap>front-back+.05)&(gap<front-back+6.5)):
                    normal=radials[q];base_x=unit(np.cross(normal,np.eye(3)[np.argmin(abs(normal))]));base_z=unit(np.cross(base_x,normal))*np.sign(np.linalg.det(A));theta=np.deg2rad(np.arange(0,360,12))
                    xs=base_x[None]*np.cos(theta[:,None])+base_z[None]*np.sin(theta[:,None]);zs=unit(np.cross(xs,normal))*np.sign(np.linalg.det(A))
                    Q=np.stack((xs,np.broadcast_to(normal,xs.shape),zs),1)
                    edgeB=pB[pB@normal>hi[q]-.75].mean(0)
                    edgeF=pF[pF@normal<lo[q]+.75].mean(0)
                    xx=xs@(edgeF-edgeB)+(low+outer)*.5
                    use=np.flatnonzero((xx>195)&(xx<outer+2))
                    if not len(use):continue
                    Q=Q[use];offset=np.zeros((len(Q),3));offset[:,0]=(low+outer)*.5-Q[:,0]@edgeB;offset[:,1]=(front+back-lo[q]-hi[q])*.5;offset[:,2]=-Q[:,2]@edgeB
                    for level in opt.get('levels',[-6,-22,-50,-80]):
                        tr=offset.copy();tr[:,2]+=level
                        small=cloud[sample_ids]@Q.transpose(0,2,1)+tr[:,None]
                        # Real occupied material near the free lip and clearance from the upper edge.
                        Y=small[:,:,1];X=small[:,:,0];Z=small[:,:,2];deep=np.minimum.reduce([X-low,outer-X,Y-back,front-Y,-Z]).clip(0)
                        surface_skin=(2.0-abs(Y-front)).clip(0)*((X<outer)&(Z<0)&((X>221)|(Z>-55)))
                        world=(tr*.001@A+h)@T[fr,:3,:3].transpose(0,2,1)+T[fr,None,:3,3];world=world.transpose(1,0,2)
                        over=(np.linalg.norm(world-g[fr,sh,:3,3],axis=2)-length+.018).clip(0)*1000
                        cv=(tr*.001@A+h)@cam[:,:3,:3].transpose(0,2,1)+cam[:,None,:3,3];uv=cv[:,:,:2]/cv[:,:,2:]*K[:,None,:2]+K[:,None,2:]
                        miss=np.maximum([12,12]-uv,uv-[628,348]).max(2).clip(0)
                        ori=T[a,:3,:3]@A.T@Q
                        angle=np.rad2deg(Rot.from_matrix(g[a,wr,:3,:3].T@ori).magnitude())
                        score=1.6*(gap[q]-front+back-2.5)**2+16*over.max(1)**2+.022*np.mean(miss**2,axis=0)+.0013*angle**2+3*np.sum(deep**2,1)+.2*np.sum(surface_skin**2,1)
                        for i in np.argsort(score)[:3]:
                            pool.append((float(score[i]),f,j,thumb_front,Q[i].copy(),tr[i].copy(),float(level)))
    best=None;ranked=sorted(pool,key=lambda t:t[0]); tested=0
    for score,f,j,thumb_front,Q,tr,level in ranked[:3000]:
        if best and score>best[0]:break
        C=(clouds[f]@Q.T+tr)*.001@A+h;hits=raycross(sc,C,edges)
        if best and score+hits*150>best[0]:continue
        hull=0
        for fr0 in (a,232,b-1):
            U=SH[fr0]@T[fr0];hull+=raycross(shell,C@U[:3,:3].T+U[:3,3],edges)
        tested+=1;total=score+150*hits+130*hull
        if best is None or total<best[0]:best=total,f,j,thumb_front,Q,tr,level,hits,hull
    if best is None:raise ValueError('no exterior pinch aperture matched the measured free flange')
    total,f,j,thumb_front,Q,tr,level,hits,hull=best;N=np.eye(4);N[:3,:3]=A.T@Q;N[:3,3]=tr*.001@A+h
    n=len(g);target=T@N;w=smoothstep(np.arange(n)/max(1,a-4));vpos=g[:,wr,:3,3]*(1-w[:,None])+target[:,:3,3]*w[:,None]
    # Raise and pass around the edge before closing the digits.
    vpos+=(np.sin(np.pi*w)**2)[:,None]*(T[a,:3,:3]@A.T@np.array(opt.get('approach',[.045,.02,.065])))
    O=g[:,wr,:3,:3]@Rot.from_rotvec(Rot.from_matrix(g[:,wr,:3,:3].transpose(0,2,1)@target[:,:3,:3]).as_rotvec()*w[:,None]).as_matrix()
    reach(x,g,'L',vpos-g[:,wr,:3,3],O)
    for digit in ('Thumb','Index','Mid','Ring','Pinky'):
        for l in (1,2,3):
            t=names.index('L_'+digit+str(l));base_r=x[:,t,:3,:3].copy();x[:,t,:3,:3]=base_r@Rot.from_rotvec(Rot.from_matrix(base_r.transpose(0,2,1)@base_r[f]).as_rotvec()*w[:,None]).as_matrix()
    rec=dict(donor=f,opposing_digit=j,thumb_on_front=thumb_front,thickness_mm=float(front-back),flange_width_mm=float(outer-low),height_below_top_mm=-level,material_from_wrist=N.tolist(),search_skin_crossings=hits,search_shell_crossings=hull,rays_tested=tested,score=float(total))
    print(rec,flush=True)
    write_task(row,src,cfg,z,x,np.load(meta['worker'])['local'],[rec],dict(wrist_matrix=target,approach_weight=w))
for k in jobs:solve(k)
