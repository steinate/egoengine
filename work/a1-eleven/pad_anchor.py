"""Track two actual material points using fingertip joints, preserving the accepted wrist path."""
from fit_surface import *
from solver import schedule
from scipy.optimize import least_squares

def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input'];parent=run/read(root/'keys.json')[k]
    src=parent/'smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);cfg=read(src.with_name('config.json'));opts=read(root/'options.json');save={};rec=[]
    for eid,e in enumerate(cfg['interaction_windows']):
        side=e['side'][0].upper();a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side);sc,inv=surface(Geometry(run,dict(m,key=k)),e)
        if sc is None:continue
        def points(f,G):return sk.points(G)*.001@inv[f,:3,:3].T+inv[f,:3,3]
        pool=[]
        for f in range(a,b,4):
            P=points(f,g[f]);result=sc.compute_closest_points(tensor(P),nthreads=1);q=result['points'].numpy();nn=result['primitive_normals'].numpy();dist=np.linalg.norm(P-q,axis=1)
            for digit in range(1,4):
                ids=np.array([d[np.argmin(dist[d])] for d in [sk.tip[0],sk.tip[digit]]]);angle=nn[ids[0]]@nn[ids[1]]
                if angle>-.45:continue
                cost=1000*dist[ids].sum()+abs(f-(a+b)/2)*.003
                pool.append((cost,f,digit,ids,q[ids]))
        if not pool:continue
        _,f0,dig,verts,anchors=min(pool,key=lambda t:t[0]);knots=np.unique(np.r_[np.arange(a,b,4),b-1]);channels=[]
        for digit,vertex,anchor in zip((0,dig),verts,anchors):
            label=('Thumb','Index','Mid','Ring','Pinky')[digit];js=[names.index(side+'_'+label+str(i)) for i in (1,2,3)]
            ix=np.unique(np.r_[sk.digit[digit][::14],sk.tip[digit][::8],vertex]);j0=np.flatnonzero(ix==vertex)[0];prev=np.zeros(4);params=[];coef=sk.coef[ix]
            for f in knots:
                def loss(theta):
                    G=g[f].copy()
                    for j,level,axial in zip(js,(1.,.72,.40),(1.,0.,0.)):
                        mat=x[f,j].copy();vec=theta[:3]*level+np.array([0.,theta[3]*axial,0.])
                        mat[:3,:3]=mat[:3,:3]@Rotation.from_rotvec(vec).as_matrix();G[j]=G[prior['parents'][j]]@mat
                    pos=(coef@G[sk.bones,:3,:].transpose(0,2,1).reshape(-1,3))@inv[f,:3,:3].T+inv[f,:3,3]
                    sd=1000*sc.compute_signed_distance(tensor(pos),nthreads=1,nsamples=3).numpy()
                    return np.r_[1.6*(pos[j0]-anchor)*1000,.7*(sd+.6).clip(max=0),theta*3.5,(theta-prev)*3.]
                sol=least_squares(loss,prev,jac=lambda u:np.column_stack([(loss(u+basis*.001)-loss(u))/.001 for basis in np.eye(4)]),bounds=(-.42,.42),max_nfev=14)
                prev=sol.x;params.append(prev.copy())
            t=np.arange(len(x));q=np.stack([np.interp(t,knots,col) for col in np.asarray(params).T],1);q=gaussian_filter1d(q,opts.get('sigma',2.),axis=0)*schedule(len(x),a,b)[:,None]
            for j,level,axial in zip(js,(1.,.72,.40),(1.,0.,0.)):
                vec=q[:,:3]*level;vec[:,1]+=q[:,3]*axial;x[:,j,:3,:3]=x[:,j,:3,:3]@Rotation.from_rotvec(vec).as_matrix()
            save[str(eid)+label]=q;channels.append(dict(digit=label,vertex=int(vertex),material_point_m=anchor.tolist()))
        rec.append(dict(event=eid,donor=int(f0),digits=channels,interval=[a,b]))
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],rec,save)
for k in jobs:solve(k)
