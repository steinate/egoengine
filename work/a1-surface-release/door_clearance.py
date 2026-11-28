from fit_surface import *
k='heat_the_food_in_the_microwave';r=next(r for r in rows if r['key']==k);m=r['config']['views']['tasks']['input'];src=run/'a1-contact-refit-v27/smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));data=dict(np.load(src));x=data['local'].copy();g=fk(x,prior['parents'],data['world_transform']);geo=Geometry(run,dict(m,key=k));side='L';sk=Skin(run/'a1-slender-grip/skin-L.npz',prior,side);faces=np.load(run/'a1-slender-grip/skin-L.npz')['tri'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
ev=next(e for e in r['config']['interaction_windows'] if e['side']=='left');sc,inv=surface(geo,ev);T=np.linalg.inv(inv);N=len(x);t=np.arange(N);w=np.clip((t-463)/22,0,1)*np.clip((574-t)/30,0,1);w=w*w*(3-2*w)
pp={f:(sk.points(g[f])*.001)@inv[f,:3,:3].T+inv[f,:3,3] for f in np.flatnonzero(w)}
test=[492,520,*[f for f in pp if f not in (492,520)]];dirs=unit(np.asarray([[a,b,c] for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1) if (a,b,c)!=(0,0,0)]))
best=None
for length in (.0006,.001,.0017,.0025,.0038,.005,.007):
    for dr in dirs:
        offset=dr*length;ok=True
        for f in test:
            if raycross(sc,pp[f]+offset*w[f],edges)>=3:ok=False;break
        if ok:best=offset;break
    if best is not None:break
if best is None:raise ValueError('No exterior correction')
q=(T[:,:3,:3]@best)*w[:,None];wr=names.index('L_Hand');reach(x,g,side,q,g[:,wr,:3,:3]);write_task(r,src,cfg,data,x,np.load(m['worker'])['local'],[{'side':'L','displacement_in_door_frame_m':best.tolist(),'tested_frames':[int(f) for f in test]}],{'L':q})
