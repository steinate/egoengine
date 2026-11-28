"""Measure native thumb/finger opposition and contact patch size across each official interaction window."""
from fit_surface import *
for k in jobs:
 r=next(r for r in rows if r['key']==k);v=r['recorded_view'];m=r['config']['views'][v]['input'];p=root/'smooth'/k/'worker.npz';z=np.load(p);g=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(m,key=k));report=[]
 for e in r['config']['interaction_windows']:
    a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper();sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);sc,inv=surface(geo,e);out=[]
    if sc is None:continue
    for f in range(a,b):
        P=sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3];q=sc.compute_closest_points(tensor(P),nthreads=1)
        pts=q['points'].numpy();norm=q['primitive_normals'].numpy();ds=np.linalg.norm(P-pts,axis=1)*1000
        pp=[ids[ds[ids].argmin()] for ids in sk.tip];ng=norm[pp];dot=(ng[1:]*ng[0]).sum(1)
        out.append(dict(frame=f,minimum_pad_gaps_mm=ds[pp].round(3).tolist(),patch_samples_4mm=[int((ds[ix]<=4).sum()) for ix in sk.tip],thumb_other_normal_cosine=dot.round(3).tolist()))
    report.append(dict(side=s,begin=a,end=b,frames=out))
 (root/(k+'.fingers.json')).write_text(json.dumps(dict(worker_sha256=sha(p),events=report)))
