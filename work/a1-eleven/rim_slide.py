"""Place the existing left-hand pinch along the same top lip, preserving the original wrist roll."""
from fit_surface import *
from solver import schedule
def refine(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';z=dict(np.load(src));cfg=read(src.with_name('config.json'))
    x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);opt=read(root/'options.json');e=cfg['interaction_windows'][0]
    a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper();wr=names.index(s+'_Hand')
    sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);sc,inv=surface(Geometry(run,dict(m,key=k)),e);T=np.linalg.inv(inv)
    motion=inv[a]@T;f=np.argmax(Rotation.from_matrix(motion[:,:3,:3]).magnitude());M=motion[f];axis=unit(Rotation.from_matrix(M[:3,:3]).as_rotvec())
    hinge=np.linalg.lstsq(np.vstack([np.eye(3)-M[:3,:3],axis]),np.r_[M[:3,3],0.],rcond=None)[0]
    hand=sk.points(g[a])*.001@inv[a,:3,:3].T+inv[a,:3,3];tip=sk.tip[1];dist=sc.compute_distance(tensor(hand[tip]),nthreads=1).numpy()
    anchor=hand[tip[dist.argmin()]];r=hinge-anchor;direction=unit(r-axis*(r@axis))
    # Find the actual top-edge tangent from the nearby mesh, rather than moving through a bevel.
    G=inv[a,:3,:3];up=unit(G@np.array([0.,0.,1.]));pts=[]
    for offset in np.linspace(.018,.09,9):
        p=anchor+direction*offset
        pts.append(sc.compute_closest_points(tensor(p[None]),nthreads=1)['points'].numpy()[0])
    tangent=unit(pts[-1]-pts[0]);tangent=unit(tangent-up*(up@tangent))
    weight=schedule(len(x),a,b);move=(T[:,:3,:3]@tangent)*weight[:,None]*opt['slide']
    rootmove=np.array(opt.get('root_m',[0,0,0]));ro=int(np.flatnonzero(prior['parents']<0)[0]);x[:,ro,:3,3]+=np.linalg.solve(z['world_transform'][:3,:3],rootmove)
    shifted=fk(x,prior['parents'],z['world_transform'])
    reach(x,shifted,s,move-rootmove,g[:,wr,:3,:3])
    recipe=dict(side=s,edge_tangent=tangent.tolist(),hinge_distance_m=float(np.linalg.norm(r-axis*(r@axis))),slide_m=opt['slide'],fixed_root_shift=rootmove.tolist(),interval=[a,b])
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[recipe],dict(wrist_translation_m=move,root_shift_m=rootmove))
for k in jobs:refine(k)
