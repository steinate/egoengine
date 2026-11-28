"""Search collision-tested rolls around native contact pads while preserving the recorded grip aperture."""
from solver import schedule
from fit_surface import *
def solve(k):
 r=next(r for r in rows if r['key']==k);v=r['recorded_view'];m=r['config']['views'][v]['input'];src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';z=dict(np.load(src));cfg=read(src.with_name('config.json'));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);n=len(x);geo=Geometry(run,dict(m,key=k));cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz');opts=read(root/'options.json')
 shell=shell_geometry(m) if r['cat']=='关节机构操作' else None;records=[];sv={}
 for s in 'LR':
    wr,sh,el=[names.index(s+'_'+j) for j in ('Hand','Upperarm','Forearm')];sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);faces=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[0,2]]]),axis=1),axis=0)
    wrist=g[:,wr].copy();ids,pads=sample_skin(sk);ids=ids[::3];pads=[np.flatnonzero(np.isin(ids,t)) for t in sk.tip]
    for j,e in enumerate(cfg['interaction_windows']):
        if e['side'][0].upper()!=s or j not in opts.get('events',[0]):continue
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));fr=np.unique(np.r_[np.linspace(a,b-1,9).astype(int),np.arange(a,min(a+64,b),11)]).astype(int);mid=fr[len(fr)//2]
        sc,inv=surface(geo,e)
        if sc is None:continue
        T=np.linalg.inv(inv);CT=cam['T_camera_cv_from_world']@T;K=cam['K_fx_fy_cx_cy'];full=np.stack([sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3] for f in fr]);P=full[:,ids]
        dist=sc.compute_distance(tensor(P),nthreads=1).numpy();tip=np.stack([p[np.argmin(dist[:,p],axis=1)] for p in pads],1);index=np.arange(len(fr))
        # Choose a pair of stable native skin vertices, then take them with the moving hand through approach and release.
        m0=len(fr)//2;td=dist[m0,tip[m0]];other=1+np.argmin(td[1:]);idx0,idx1=ids[tip[m0,[0,other]]]
        A=(full[:,idx0]+full[:,idx1])*.5;d=unit(full[:,idx1]-full[:,idx0]);side=np.broadcast_to([0.,0.,1.],d.shape)@inv[mid,:3,:3].T
        ww=(inv@g[:,wr])[:,:3,3];S=g[fr,sh,:3,3];E=g[fr,el,:3,3];W=g[fr,wr,:3,3];l=np.linalg.norm(W-E,axis=1)+np.linalg.norm(E-S,axis=1)
        u=CT[mid,0,:3];vv=CT[mid,1,:3];dir1=unit(u);dir2=unit(vv);cc=opts.get('offset_mm',[0,18,38]);dirs=[np.zeros(3)]+[sgn*dm*dd/1000 for dm in cc if dm for sgn in (-1,1) for dd in (dir1,dir2)]
        result=[]
        for axid,ax in enumerate([d,side,unit(np.cross(d,side))]):
            for angle in range(-150,151,15):
                rot=Rotation.from_rotvec(ax*np.deg2rad(angle)).as_matrix()
                for delta in dirs:
                    vtx=(P-A[:,None])@rot.transpose(0,2,1)+A[:,None]+delta
                    D=sc.compute_distance(tensor(vtx),nthreads=1).numpy()*1000;tips=np.stack([D[:,p].min(1) for p in pads],1);deep=(-sc.compute_signed_distance(tensor(vtx),nthreads=1,nsamples=1).numpy()*1000).max(1).clip(0)
                    pos=(rot@(ww[fr]-A)[...,None])[...,0]+A+delta
                    wp=(T[fr,:3,:3]@pos[...,None])[...,0]+T[fr,:3,3]
                    cover=(np.linalg.norm(wp-S,axis=1)-l+.002).clip(0)*1000
                    tips3=np.stack([vtx[:,p].mean(1) for p in pads]+[pos],1)
                    cv=tips3@CT[fr,:3,:3].transpose(0,2,1)+CT[fr,None,:3,3];uv=cv[:,:,:2]/cv[:,:,2:]*K[fr,None,:2]+K[fr,None,2:]
                    margin=np.maximum(26-uv,uv-[614,334]).max(2).clip(0);visible=np.sort(margin[:,:5],1)[:,2]
                    cost=20*np.mean(deep**2)+12*np.mean((np.sort(tips,axis=1)[:,1]-2).clip(0)**2)+40*np.mean(cover**2)+.22*np.mean(visible**2)+.13*np.mean(margin[:,5]**2)+.001*angle**2+.001*np.linalg.norm(delta*1000)**2
                    if k.startswith('organize'):cost+=2*np.mean((tips[:,0]-2.5).clip(0)**2)
                    result.append((cost,axid,angle,delta,rot))
        rank=[]
        for cost,i,angle,delta,rot in sorted(result,key=lambda v:v[0])[:100]:
            if rank and cost>min(t[0] for t in rank):break
            hits=[]
            for ii,f in enumerate(fr):
                val=(full[ii]-A[ii])@rot[ii].T+A[ii]+delta;cnt=raycross(sc,val,edges)
                if shell:
                    H=shell[1][f]@T[f];cnt+=raycross(shell[0],val@H[:3,:3].T+H[:3,3],edges)
                hits.append(cnt)
            rank.append((cost+np.mean(np.minimum(hits,1000))*260,i,angle,delta))
        score,i,angle,delta=min(rank,key=lambda v:v[0]);q=np.stack([sk.points(gg)[[idx0,idx1]]*.001 for gg in g]);local=q@inv[:,:3,:3].transpose(0,2,1)+inv[:,None,:3,3];anchor=local.mean(1);ax=unit(local[:,1]-local[:,0]) if i!=1 else np.tile(side[0],(n,1))
        if i==2:ax=unit(np.cross(ax,side[0]))
        w=schedule(n,a,b)
        if 'phase' in opts and k in opts['phase']:
            a1,b1=opts['phase'][k];w=schedule(n,a1,b1)
        if opts.get('constant'):w[:]=1
        rot=T[:,:3,:3]@Rotation.from_rotvec(ax*w[:,None]*np.deg2rad(angle)*opts.get('scale',1)).as_matrix()@inv[:,:3,:3]
        anchor=(T[:,:3,:3]@anchor[...,None])[...,0]+T[:,:3,3]
        wrist[:,:3,3]+=(rot@(g[:,wr,:3,3]-anchor)[...,None])[...,0]+anchor-g[:,wr,:3,3]+(T[:,:3,:3]@delta)*w[:,None]*opts.get('scale',1)
        wrist[:,:3,:3]=rot@wrist[:,:3,:3];records.append(dict(event=j,angle_deg=angle,axis_type=i,pad_vertices=[int(idx0),int(idx1)],slide_m=delta.tolist(),score=score))
    reach(x,g,s,wrist[:,:3,3]-g[:,wr,:3,3],wrist[:,:3,:3]);sv[s]=wrist
 write_task(r,src,cfg,z,x,np.load(m['worker'])['local'],records,sv)
for k in jobs:solve(k)
