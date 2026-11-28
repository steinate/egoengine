"""Measure near-surface skin area and opposing finger patches on the rendered geometry."""
import sys
keys=sys.argv[1:]
from auditgeom import *
physical=run/'a1-grasp-audit-1126';log=root/'patch-metrics';log.mkdir(exist_ok=True)
def measure(r,version):
    k=r['key'];v=r['recorded_view'];m=r['config']['views'][v]['input'];gref=Geometry(run,dict(m,key=k))
    wp=Path(m['worker']) if version=='baseline' else run/version/'smooth'/k/'worker.npz'
    z=np.load(wp);G=fk(z['local'],prior['parents'],z['world_transform']);output=[]
    for e in r['config']['interaction_windows']:
        if 'vertex' in e:continue
        tree,inv=surface(gref,e)
        if tree is None:continue
        side=e['side'][0].upper();mesh=run/'a1-slender-grip'/('skin-'+side+'.npz');sk=Skin(mesh,prior,side);tri=np.load(mesh)['tri'];b=e.get('start',e.get('begin'));end=e.get('end_exclusive',e.get('end'));frames=np.arange(b,end,2)
        values=[]
        for fi in frames:
            p=sk.points(G[fi])*.001;vv=p@inv[fi,:3,:3].T+inv[fi,:3,3];t=vv[tri];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5
            cp=tree.compute_closest_points(tensor(vv),nthreads=1);near=np.linalg.norm(cp['points'].numpy()-vv,axis=1)<.002
            near_area=np.sum(area*near[tri].mean(1))*1e4;points=cp['points'].numpy();ns=cp['primitive_normals'].numpy()
            p0=sk.tip[0][near[sk.tip[0]]];opposed=False
            for dd in sk.tip[1:]:
                pp=dd[near[dd]]
                if not len(p0) or not len(pp):continue
                delta=points[pp][None]-points[p0][:,None];dist=np.linalg.norm(delta,axis=-1)
                if np.any((ns[p0]@ns[pp].T<-.35)&(dist>.003)):opposed=True;break
            values.append([near_area,opposed])
        a=np.asarray(values);output.append({'side':side,'target':e.get('object',e.get('link')),'start':b,'end_exclusive':end,'stride':2,'median_skin_area_within_2mm_cm2':round(float(np.median(a[:,0])),3),'opposed_tip_surface_pct':round(float(a[:,1].mean()*100),1)})
    return {'worker_sha256':sha(wp),'events':output}
for kv in keys:
    k,ver=kv.split(':');r=next(r for r in rows if r['key']==k)
    for v in ['baseline',ver]:
        p=log/(k+'--'+v+'.json')
        if not p.exists():p.write_text(json.dumps(measure(r,v)))
