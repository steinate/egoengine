"""Refine residual pad separation and table clearance after fitting the target surface."""
from fit_surface import *

def refine(row):
    k=row['key']; view=row['recorded_view']; m=row['config']['views'][view]['input']
    parent=run/read(root/'keys.json')[k]; src=parent/'smooth'/k/'worker.npz'
    cfg=read(src.with_name('config.json')); data=dict(np.load(src)); x=data['local'].copy()
    geom=Geometry(run,dict(m,key=k)); N=len(x); table=tables[k].get('corners')
    if table:
        table=np.array(table); hull=ConvexHull(table[:,:2]).equations; top=np.median(table[:,2])
    gaps=read(parent/'result'/(k+'.json'))['events']
    reject=read(parent/'scores'/(k+'.json'))['rejections']; rec=[];save={}
    for side in 'LR':
        wrist=names.index(side+'_Hand'); sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side)
        if any('velocity' in v or 'jerk' in v or 'acceleration' in v for v in reject):
            js=[j for j,n in enumerate(names) if n.startswith(side+'_') and (n[2:] in ('Upperarm','Forearm','Hand') or n[2:-1] in ('Thumb','Index','Mid','Ring','Pinky'))]
            mats=x[:,js,:3,:3];q=Rotation.from_matrix(mats.reshape(-1,3,3)).as_quat().reshape(N,len(js),4)
            q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1),axis=0)[:,:,None]
            x[:,js,:3,:3]=Rotation.from_quat(gaussian_filter1d(q,2.4,axis=0,mode='nearest').reshape(-1,4)).as_matrix().reshape(mats.shape)
        g=fk(x,prior['parents'],data['world_transform']);off=np.zeros((N,3))
        if table is not None and len(table):
            raw=[]
            for i in range(N):
                p=sk.points(g[i])*.001; inside=(p[:,:2]@hull[:,:2].T+hull[:,2]).max(1)<0
                raw.append(max(0,top+.0008-p[inside,2].min()) if inside.any() else 0)
            if max(raw)>.0015:
                off[:,2]=gaussian_filter1d(maximum_filter1d(raw,7),1.5);rec.append(dict(side=side,table_lift_m=max(raw)))
        reach(x,g,side,off,g[:,wrist,:3,:3]);save[side+'_wrist']=off;g=fk(x,prior['parents'],data['world_transform'])
        for ev,win in zip(gaps,row['config']['interaction_windows']):
            if ev['side']!=side or 'vertex' in win or (not ev['two_gap'] and '握持距离' not in reject):continue
            sc,inv=surface(geom,win)
            if sc is None:continue
            a=max(0,ev['b']-8);b=ev['end'];frames=np.unique(np.r_[np.arange(a,b,6),b-1]);offsets=[]
            for f in frames:
                M=inv[f];P=sk.points(g[f])*.001
                def dist(points):return sc.compute_distance(tensor(points@M[:3,:3].T+M[:3,3]),nthreads=1).numpy()
                ds=dist(P);idx=[0,1+np.argmin([min(ds[h]) for h in sk.tip[1:]])];params=np.zeros((5,3))
                for digit in idx:
                    label=('Thumb','Index','Mid','Ring','Pinky')[digit]
                    chain=[names.index(side+'_'+label+str(n)) for n in (1,2,3)]
                    ids=sk.tip[digit]; j=ids[np.argmin(ds[ids])]
                    if ds[j]<.0018:continue
                    xyz=P[j]@M[:3,:3].T+M[:3,3];near=sc.compute_closest_points(tensor(xyz[None]),nthreads=1)['points'].numpy()[0]
                    def pose(v):
                        G=g[f].copy();Q=Rotation.from_rotvec(v).as_matrix()
                        for bone in chain:
                            L=x[f,bone].copy();L[:3,:3]=L[:3,:3]@Q;G[bone]=G[prior['parents'][bone]]@L
                        return sk.points(G)*.001
                    J=np.column_stack([(pose(ax*.012)[j]-P[j])/.012 for ax in np.eye(3)])
                    delta=(near-xyz)@M[:3,:3];v=np.linalg.solve(J.T@J+np.eye(3)*.00009,J.T@delta)
                    if np.linalg.norm(v)>.19:v*=.19/np.linalg.norm(v)
                    best=ds[j]
                    for gain in (.4,.7,.95):
                        pp=pose(v*gain);d=dist(pp[ids]).min()
                        if d<best and d>.0003:params[digit]=v*gain;best=d
                offsets.append(params)
            angles=np.zeros((N,5,3));offs=np.array(offsets);t=np.arange(N)
            for j in range(5):
                for u in range(3):angles[:,j,u]=np.interp(t,frames,offs[:,j,u])*np.clip((t-a+12)/12,0,1)*np.clip((b+12-t)/12,0,1)
            angles=gaussian_filter1d(angles,3,axis=0)
            for j,lab in enumerate(('Thumb','Index','Mid','Ring','Pinky')):
                Q=Rotation.from_rotvec(angles[:,j]).as_matrix()
                for n in [1,2,3]:
                    bone=names.index(side+'_'+lab+str(n));x[:,bone,:3,:3]=x[:,bone,:3,:3]@Q
            rec.append(dict(side=side,event=ev['idx'],range=[a,b]));save[side+str(ev['idx'])]=angles
    write_task(row,src,cfg,data,x,np.load(m['worker'])['local'],rec,save)
for k in jobs:refine(next(row for row in rows if row['key']==k))
