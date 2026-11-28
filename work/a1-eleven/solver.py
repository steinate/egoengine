"""Fit a material contact patch once per object event and keep a continuous elbow branch."""
from fit_surface import *
from scipy.optimize import least_squares

def schedule(n, a, b):
    t=np.arange(n)
    w=np.clip((t-a+34)/32,0,1)*np.clip((b+34-t)/32,0,1)
    return w*w*(3-2*w)

def patch(sk,g,event,geom,shell,cam,method):
    sc,inv=surface(geom,event)
    if sc is None:
        tri,T=inv
        if not np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.eye(3),atol=1e-4):return None
        sc=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));inv=np.linalg.inv(T)
    T=np.linalg.inv(inv);a=event.get('start',event.get('begin'));b=event.get('end_exclusive',event.get('end'));ts=np.unique(np.linspace(a,b-1,9).astype(int));ref=ts[len(ts)//2]
    ids,pads=sample_skin(sk)
    # Fit with the distal pads plus uniformly sampled skin. The independent whole-episode audit uses every triangle.
    ids=ids[::2];pads=[np.flatnonzero(np.isin(ids,t)) for t in sk.tip]
    p=np.stack([sk.points(g[f])[ids]*.001 for f in ts]);p=p@inv[ts,:3,:3].transpose(0,2,1)+inv[ts,None,:3,3]
    CT=cam['T_camera_cv_from_world'][ts]@T[ts];K=cam['K_fx_fy_cx_cy'][ts]
    near=sc.compute_closest_points(tensor(p[len(ts)//2]),nthreads=1)['points'].numpy()
    anchor=np.mean([near[j[np.argmin(np.linalg.norm(near[j]-p[len(ts)//2,j],axis=1))]] for j in pads[:3]],axis=0)
    # Work in camera right, down, and depth at the source middle frame for well-conditioned translations.
    basis=CT[len(ts)//2,:3,:3];u=CT[len(ts)//2,:3,:3]@anchor+CT[len(ts)//2,:3,3];uv=u[:2]/u[2]*K[len(ts)//2,:2]+K[len(ts)//2,2:]
    direction=np.sign(np.r_[[320,180]-uv,0]);safe=lambda x:np.maximum(x,0)
    def loss(q):
        rot=Rotation.from_rotvec(q[3:]/100).as_matrix();d=q[:3]@basis/1000
        v=(p-anchor)@rot.T+anchor+d
        near=sc.compute_closest_points(tensor(v),nthreads=1)
        delta=v-near['points'].numpy();dist=np.linalg.norm(delta,axis=2)*1000
        closest=np.stack([j[np.argmin(dist[:,j],axis=1)] for j in pads],1);fr=np.arange(len(ts))[:,None]
        gaps=dist[fr,closest];touch=v[fr,closest];normal=near['primitive_normals'].numpy()[fr,closest]
        cv=touch@CT[:,:3,:3].transpose(0,2,1)+CT[:,None,:3,3];uv=cv[:,:,:2]/cv[:,:,2:]*K[:,None,:2]+K[:,None,2:]
        margin=np.maximum(22-uv,uv-[618,338]).max(2).clip(0)
        groups=np.argsort(gaps[:,1:],axis=1)[:,:2]+1
        sel=np.c_[np.zeros(len(ts),int),groups] if method=='pinch' else np.argsort(gaps,axis=1)[:,:3]
        nontouch=safe(gaps[fr,sel]-1.5)
        sd=sc.compute_signed_distance(tensor(v),nthreads=1,nsamples=3).numpy()*1000
        blocks=[2.0*nontouch,.52*margin[fr,sel],1.4*safe(.5-np.sort(sd,axis=1)[:,:5]),.028*q[:3],.033*q[3:]]
        if method=='pinch':
            opp=(normal[:,0]*normal[np.arange(len(ts)),groups[:,0]]).sum(1);blocks.append(2.5*safe(opp+.2))
        if shell:
            H=shell[1][ts]@T[ts];hv=v@H[:,:3,:3].transpose(0,2,1)+H[:,None,:3,3]
            ds=shell[0].compute_signed_distance(tensor(hv),nthreads=1,nsamples=3).numpy()*1000
            blocks.append(3.5*safe(1.2-np.sort(ds,axis=1)[:,:5]))
        return np.concatenate([x.ravel() for x in blocks])
    bounds=np.array([170,140,85,120,120,120])
    guesses=[np.zeros(6),np.r_[direction*[50,30,0],[0,0,22]],np.r_[direction*[100,55,0],[0,0,-35]]]
    def jac(q):
        f=loss(q);return np.stack([(loss(q+v*.35)-f)/.35 for v in np.eye(6)],axis=1)
    best=min((least_squares(loss,q,jac=jac,bounds=(-bounds,bounds),max_nfev=24,ftol=.002) for q in guesses),key=lambda v:v.cost)
    return T,anchor,best.x[:3]@basis/1000,best.x[3:]/100

def steer(x,g,side,targets,cam,ranges):
    sh,el,wr=[names.index(side+'_'+v) for v in ('Upperarm','Forearm','Hand')]
    S,E,W=[g[:,j,:3,3] for j in (sh,el,wr)];axis=unit(W-S);opt=np.zeros(len(g))
    lateral=unit(g[:,names.index('R_Upperarm'),:3,3]-g[:,names.index('L_Upperarm'),:3,3])*(1 if side=='R' else -1)
    for a,b in ranges:
        fr=np.unique(np.linspace(a,b-1,18).astype(int));eye=cam['T_world_from_camera_cv'][fr,:3,3]
        gaze=targets[fr]-eye;depth=np.linalg.norm(gaze,axis=1);gaze=unit(gaze);w=schedule(len(g),a,b)
        trials=[]
        for ang in range(-84,85,4):
            Q=Rotation.from_rotvec(axis[fr]*np.deg2rad(ang)).as_matrix();e=(Q@(E[fr]-S[fr])[...,None])[...,0]+S[fr];bad=[]
            for start,end,radius,levels in ((S[fr],e,.087,np.linspace(.05,.95,9)),(e,W[fr],.066,np.linspace(0,.76,8))):
                v=start[:,None]+levels[None,:,None]*(end-start)[:,None]-eye[:,None];t=(v*gaze[:,None]).sum(2);dist=np.linalg.norm(v-t[:,:,None]*gaze[:,None],axis=2)
                bad.append(np.where((t>=-.03)&(t<depth[:,None]-.04),(radius-dist).clip(0)*1000,0).max(1))
            med=np.maximum(0,-((e-(S[fr]+W[fr])*.5)*lateral[fr]).sum(1)-.012)*1000
            trials.append((np.mean(np.maximum(*bad)**2)+.65*np.mean(med**2)+.018*ang**2,ang))
        angle=min(trials)[1];opt+=w*np.deg2rad(angle)
    Q=Rotation.from_rotvec(axis*opt[:,None]).as_matrix();U=Q@g[:,sh,:3,:3];F=Q@g[:,el,:3,:3];x[:,sh,:3,:3]=g[:,prior['parents'][sh],:3,:3].transpose(0,2,1)@U;x[:,el,:3,:3]=U.transpose(0,2,1)@F;x[:,wr,:3,:3]=F.transpose(0,2,1)@g[:,wr,:3,:3];return opt

def solve(k):
    row=next(r for r in rows if r['key']==k);v=row['recorded_view'];m=row['config']['views'][v]['input']
    parent=read(root/'keys.json')[k];src=run/parent/'smooth'/k/'worker.npz';data=dict(np.load(src));cfg=read(src.with_name('config.json'));x=data['local'].copy();g=fk(x,prior['parents'],data['world_transform']);n=len(x)
    geo=Geometry(run,dict(m,key=k));cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz')
    shell=shell_geometry(m) if row['cat']=='关节机构操作' else None
    grip='pinch' if any(w in k for w in ['pick','rotate','teabox','waste','flip','laptop','open_the_microwave']) else 'push'
    mode=read(root/'options.json')['mode'];records=[];saved={};events=cfg['interaction_windows'];target=np.zeros((n,3));count=np.zeros(n)
    for side in 'LR':
        sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side);wr=names.index(side+'_Hand');pos=g[:,wr,:3,3];orient=g[:,wr,:3,:3].copy();offset=np.zeros_like(pos)
        for i,e in enumerate(events):
            if e['side'][0].upper()!=side:continue
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));w=schedule(n,a,b);sln=None
            if mode=='patch' and 'vertex' not in e:sln=patch(sk,g,e,geo,shell,cam,grip)
            if sln:
                T,anc,delta,rot=sln;anchor=(T[:,:3,:3]@anc)+T[:,:3,3];Q=T[:,:3,:3]@Rotation.from_rotvec(w[:,None]*rot).as_matrix()@T[:,:3,:3].transpose(0,2,1)
                offset+=(Q@(pos-anchor)[...,None])[...,0]+anchor-pos+(T[:,:3,:3]@delta)*w[:,None];orient=Q@orient
                records.append(dict(event=i,side=side,action=grip,material_anchor_m=anc.tolist(),translation_m=delta.tolist(),rotation_vector_rad=rot.tolist()))
            target[a:b]+=np.stack([sk.points(g[f])[sk.tip[1]].mean(0)*.001 for f in range(a,b)])+offset[a:b];count[a:b]+=1
        reach(x,g,side,offset,orient);saved[side+'_offset_m']=offset
    active=np.flatnonzero(count);target[active]/=count[active,None]
    for j in range(3):target[:,j]=np.interp(np.arange(n),active,target[active,j])
    if mode=='swivel':
        g=fk(x,prior['parents'],data['world_transform']);ranges=[(e.get('start',e.get('begin')),e.get('end_exclusive',e.get('end'))) for e in events]
        for side in 'LR':saved[side+'_elbow_rad']=steer(x,g,side,target,cam,ranges)
        records.append(dict(objective='forearm clearance on the ray from the calibrated camera to the contact, plus lateral elbow and slew costs'))
    write_task(row,src,cfg,data,x,np.load(m['worker'])['local'],records,saved)
if __name__=='__main__':
    for k in jobs:solve(k)
