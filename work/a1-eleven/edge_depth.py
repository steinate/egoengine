"""Measure front-to-back thickness beside the actual lip, away from coincident double-sided triangles."""
from fit_surface import *
for k in jobs:
    r=next(r for r in rows if r['key']==k);m=r['config']['views']['tasks']['input'];z=np.load(root/'smooth'/k/'worker.npz');g=fk(z['local'],prior['parents'],z['world_transform']);event=r['config']['interaction_windows'][0];sc,inv=surface(Geometry(run,dict(m,key=k)),event);s=event['side'][0].upper();sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);f=108
    P=sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3];near=sc.compute_closest_points(tensor(P),nthreads=1);pts=near['points'].numpy();N=near['primitive_normals'].numpy();gap=np.linalg.norm(P-pts,axis=1)
    v=sk.tip[0][gap[sk.tip[0]].argmin()];pt=pts[v];normal=unit(N[v]);up=unit(inv[f,:3,2]-normal*(inv[f,:3,2]@normal));lat=np.cross(normal,up)
    samples=[]
    for x in np.arange(-.135,.136,.01):
        for h in np.arange(-.095,.046,.005):
            c=pt+lat*x+up*h
            def hit(sign):
                eye=c+sign*normal*.60;r=np.r_[eye,-normal*sign];z=sc.cast_rays(tensor(r[None]),nthreads=1);t=z['t_hit'].numpy()[0]
                return (eye-sign*normal*t,z['primitive_normals'].numpy()[0]) if np.isfinite(t) else None
            A,B=hit(1),hit(-1)
            if A is None or B is None:continue
            a,n1=A;b,n2=B;w=np.linalg.norm(a-b)
            if .004<w<.085 and abs(n1@normal)>.68 and abs(n2@normal)>.68:samples.append(dict(centre=((a+b)*.5).tolist(),points=[a.tolist(),b.tolist()],width_mm=1000*w,offset_xy_mm=[1000*x,1000*h]))
    (root/(k+'.edge-thickness.json')).write_text(json.dumps(dict(samples=samples,near=pt.tolist(),normal=normal.tolist(),native_worker=sha(root/'smooth'/k/'worker.npz'))));print(k,len(samples),sorted(samples,key=lambda e:np.linalg.norm(e['offset_xy_mm']))[:1])
