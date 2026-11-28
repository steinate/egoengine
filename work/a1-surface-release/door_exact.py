"""Refit the contact hand using the realized full-arm FK when testing exterior offsets."""
from fit_surface import *
k='heat_the_food_in_the_microwave';r=next(r for r in rows if r['key']==k);m=r['config']['views']['tasks']['input'];src=run/'a1-contact-refit-v27/smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));data=dict(np.load(src));x=data['local'].copy();g=fk(x,prior['parents'],data['world_transform']);geo=Geometry(run,dict(m,key=k));sk=Skin(run/'a1-slender-grip/skin-L.npz',prior,'L');faces=np.load(run/'a1-slender-grip/skin-L.npz')['tri'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
ev=next(e for e in r['config']['interaction_windows'] if e['side']=='left');sc,inv=surface(geo,ev);T=np.linalg.inv(inv);N=len(x);t=np.arange(N);w=np.clip((t-446)/28,0,1);w=w*w*(3-2*w)
test=[492,520]+[int(f) for f in np.flatnonzero(w) if f not in (492,520)];dirs=unit(np.array([[-1.,0,1]]+[[a,b,c] for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1) if (a,b,c)!=(0,0,0)]));wr=names.index('L_Hand');sol=None
for length in [.0011,.0022,.0035,.005,.007,.009]:
    for u in dirs:
        off=(T[:,:3,:3]@u)*(w*length)[:,None];y=x.copy();reach(y,g,'L',off,g[:,wr,:3,:3]);G=fk(y,prior['parents'],data['world_transform']);ok=True
        for f in test:
            p=(sk.points(G[f])*.001)@inv[f,:3,:3].T+inv[f,:3,3];du=sc.compute_distance(tensor(p),nthreads=1).numpy()
            if du.min()>.011:continue
            if raycross(sc,p,edges[du[edges].min(1)<.018])>=3:
                ok=False;test.remove(f);test.insert(0,f);break
        if ok:sol=(u*length,off,y);break
    if sol is not None:break
if sol is None:raise ValueError('No realized pose satisfies the entire contact interval')
vec,off,y=sol;write_task(r,src,cfg,data,y,np.load(m['worker'])['local'],[{'side':'L','displacement_in_door_frame_m':vec.tolist(),'verified_native_frames':len(test)}],{'L':off})
