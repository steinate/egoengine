from fit_surface import *
r=next(r for r in rows if r['key']=='heat_the_food_in_the_microwave');k=r['key'];v=r['recorded_view'];m=r['config']['views'][v]['input'];gref=Geometry(run,dict(m,key=k))
src=root.parent/'a1-contact-refit-v7/smooth'/k/'worker.npz';d=np.load(src);g=fk(d['local'],prior['parents'],d['world_transform']);house,HT=shell_geometry(m)
for e in r['config']['interaction_windows']:
 sc,inv=surface(gref,e);s=e['side'][0].upper();sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);wr=names.index(s+'_Hand')
 for f in ([475,490,500,510,530,550,600,750] if s=='L' else [110,120,140,145,165,185,194,207,215,225,243,260,270]):
    X=sk.points(g[f])*.001;dist,_=query(sc,inv[f],X);dh,_=query(house,HT[f],X);t=g[f,wr];w=t[:3,3]
    print(s,f,'wrist',w.round(3),'object world',np.linalg.inv(inv[f])[:3,3].round(3),'reach',round(np.linalg.norm(w-g[f,names.index(s+'_Upperarm'),:3,3]),3),'signed',np.round([dist.min(),dh.min()],1),'pads',[round(abs(dist[t]).min(),1) for t in sk.tip],flush=True)
