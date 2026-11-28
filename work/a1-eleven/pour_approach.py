"""Search a smooth approach corridor around the *outer* vessel volume before contact."""
from fit_surface import *
from scipy.ndimage import map_coordinates
from scipy.optimize import differential_evolution

def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));opt=read(root/'options.json')
    data=dict(np.load(src));x=data['local'].copy();e=cfg['interaction_windows'][0];a=e['start'];side=e['side'];w=names.index(side+'_Hand')
    T=np.load(run/'a1-hoi-quality'/k/'objects'/e['object']/'field.npz')['T'];F=np.load(run/'a1-pour-grip'/k/'feature.npz');field=F['grid'].T*1000
    scale=(np.array(field.shape)-1)/(F['hi']-F['lo']);skin=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side)
    fr=np.arange(a-34,a);h=np.arange(len(x));basis=[]
    for l,c,r in ((a-38,a-17,a-1),(a-21,a-8,a+1)):
        u=(h-l)/(c-l);v=(r-h)/(r-c);t=np.clip(np.minimum(u,v),0,1);basis.append(t*t*(3-2*t))
    basis=np.stack(basis,1)
    best=None;parents=prior['parents'];g=fk(x,parents,data['world_transform']);O=T[a]@np.linalg.inv(T)
    for delay in [0,14,25]:
        y=x.copy()
        js=[names.index(side+'_'+d+str(i)) for d in ('Thumb','Index','Mid','Ring','Pinky') for i in (1,2,3)]
        for f in fr:
            v=max(0,f-delay*basis[f,0]);i=int(v);C=x[i,js,:3,:3];D=x[i+1,js,:3,:3];y[f,js,:3,:3]=C@Rotation.from_rotvec(Rotation.from_matrix(C.transpose(0,2,1)@D).as_rotvec()*(v-i)).as_matrix()
        G=fk(y[fr],parents,data['world_transform']);P=np.stack([skin.points(gg) for gg in G]);P=P@O[fr,:3,:3].transpose(0,2,1)+O[fr,None,:3,3]*1000
        # Evaluate the complete distal and palmar surface of all digits, then
        # use vertices close enough to enter the vessel for the coarse search.
        center=F['center']*1000;ids=np.unique(np.r_[np.arange(0,len(skin.coef),12),np.concatenate([t[::6] for t in skin.tip])])
        base=(P[:,ids]*.001-F['lo'])*scale;B=basis[fr];sdim=np.array(field.shape)-1
        def loss(q):
            shift=B@q.reshape(2,3);coord=base+shift[:,None]*scale*.001
            clipped=coord.clip(0,sdim);dist=map_coordinates(field,clipped.reshape(-1,3).T,order=1,prefilter=False).reshape(coord.shape[:2])+np.linalg.norm((coord-clipped)/scale,axis=2)*1000
            v=np.maximum(0,1.0-dist.min(1))
            return 7*v.max()**2+(v*v).sum()+.0015*(q*q).sum()+.004*np.sum((q[:3]-q[3:])**2)
        sol=differential_evolution(loss,[(-45,45),(-45,45),(-15,30)]*2,seed=117,popsize=5,maxiter=22,tol=.01,polish=True)
        if best is None or sol.fun<best[0]:best=sol.fun,sol.x.copy(),y,delay
    cost,q,x,delay=best;correction=(basis@q.reshape(2,3))*.001
    reach(x,g,side,(O[:,:3,:3].transpose(0,2,1)@correction[:,:,None])[:,:,0],g[:,w,:3,:3])
    rec=dict(clearance_offsets_mm=q.tolist(),finger_delay_frames=int(delay),objective=float(cost),phase='approach')
    write_task(row,src,cfg,data,x,np.load(m['worker'])['local'],[*cfg['refit']['contact_solver'],rec],dict(approach_offset_m=correction))
for k in jobs:solve(k)
