"""Set clearance from both native USD convex hulls while retaining broad contact on each visible lip face."""
from fit_surface import *
from scipy.spatial import ConvexHull
from scipy.optimize import minimize
def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views']['tasks']['input'];parent=run/read(root/'keys.json')[k];src=parent/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform'])
    mesh=np.load(run/'a1-contact-refit-v93/authored-frame.npz');T=mesh['target_to_world'];inv=np.linalg.inv(T);A=mesh['basis'];h=mesh['hinge'];f=138;sk=Skin(run/'a1-slender-grip/skin-L.npz',prior,'L')
    P=((sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3]-h)@A.T)*1000;tr=((mesh['triangles_m']-h)@A.T)*1000;plane=[ConvexHull(np.unique(tr[mesh['mesh_names']==name].reshape(-1,3),axis=0)).equations for name in ('door_frame_8','glass_9')];sep=np.unique(tr[mesh['mesh_names']=='door_frame_8'][:,:,1].round(2));xlev=np.unique(tr[mesh['mesh_names']=='door_frame_8'][:,:,0].round(2))
    lo,hi=xlev[-2:];back,front=sep[-2:];thumb=P[sk.tip[0]];index=P[sk.tip[1]];depth=[P@q[:,:3].T+q[:,3] for q in plane]
    def cost(d):
        sep=[]
        for V,yy,xl in ((thumb,front,lo-23),(index,back,lo)):
            Q=V+d;dy=Q[:,1]-yy;inside=np.maximum.reduce([xl-Q[:,0],Q[:,0]-hi,-Q[:,2]-221.,Q[:,2],np.zeros(len(Q))])
            dist=np.hypot(dy,inside);dist+=20*(np.maximum(0,-dy) if yy==front else np.maximum(0,dy))
            sep.append(np.partition(dist,5)[5])
        penetration=min((v+d@q[:,:3].T).max(1).min() for v,q in zip(depth,plane))
        return 90*max(0,.15-penetration)**2+8*sum(max(0,s-3.6)**2 for s in sep)+.03*np.sum(d*d)
    opts=[]
    for seed in ([0,0,0],[1,0,0],[2,-1,1]):
        fit=minimize(cost,seed,method='Powell',bounds=[(-4,6),(-3,3),(-2,3)],options=dict(maxiter=45,xtol=.005));opts.append(fit)
    fit=min(opts,key=lambda it:it.fun);d=fit.x;world=T[:,:3,:3]@(d*.001@A);u=np.clip(np.arange(len(x))/79,0,1);w=u**3*(10+u*(6*u-15));wr=names.index('L_Hand');reach(x,g,'L',world*w[:,None],g[:,wr,:3,:3])
    print('hull clearance correction mm',d,'loss',fit.fun);write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[dict(method='authored collision hull clearance',correction_flange_mm=d.tolist(),loss=float(fit.fun))],dict(correction_mm=d,world_m=world*w[:,None]))
for k in jobs:solve(k)
