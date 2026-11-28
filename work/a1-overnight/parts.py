"""Bind this episode's anatomical targets to actual triangles, independently of the robot jaw targets."""
from inspect_motion import *
sys.path.append(str(run/'a1-hoi-quality'))
from grasp_parts import select_surface,contact_intent
from affordance import handle_hole,surface_samples
from functools import lru_cache

@lru_cache(None)
def patch(k,j):
    e=specs[k]['windows'][j];obj=e.get('object','')
    name=contact_intent(k,obj)
    if name is None:return None
    d=run/'a1-hoi-quality'/k/'objects'/obj
    if (d/'tri.npz').exists() and (d/'field.npz').exists():
        tri=np.load(d/'tri.npz')['tri'];T=np.load(d/'field.npz')['T']
    else:
        from source_mesh import Geometry as MeshGeometry
        geo=MeshGeometry(run,dict(specs[k]['input'],key=k),retain_mesh=True)
        sc,info=geo.get(e)
        if sc is not None:tri,T=geo.material_meshes[obj]
        else:
            tri,T=info;T=T.copy();init=T[0,:3,:3].copy();tri=tri@init.T
            T[:,:3,:3]=T[:,:3,:3]@np.linalg.inv(init)
            if np.abs(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3]-np.eye(3)).max()>.01:raise ValueError('nonrigid material scale')

    z=np.load(specs[k]['input']['worker']);g=fk(z['local'],prior['parents'],z['world_transform'])
    a=e.get('start',e.get('begin'));sk=skins[e['side'][0].upper()]
    p=sk.points(g[a]);pads=np.stack([p[t].mean(0)*.001 for t in sk.tip]);M=np.linalg.inv(T[a]);pads=pads@M[:3,:3].T+M[:3,3]
    up=unit(T[0,2,:3])
    if name in ('cup_handle','jug_handle') or k=='organize_the_colorful_cups':
        from handle_sector import handle_targets
        xyz,normals=surface_samples(tri,90000)
        pts,nr,ids,sector=handle_targets(tri,xyz,normals,up,pads)
        return dict(digits=ids,points=pts,normals=nr,kind='handle',intent='jug_handle' if name=='jug_handle' else 'cup_handle',up=up,**sector)
    pts,nr,ids,kind=select_surface(k,obj,tri,up,pads)
    out=dict(digits=list(map(int,ids)),points=np.asarray(pts),normals=np.asarray(nr),kind=kind,intent=name,up=up)
    return out

def near_target(k,v,j,p,tree,M,sk,m):
    ids=np.concatenate(sk.tip);vtx=p[ids]*.001@M[:3,:3].T+M[:3,3];query=tree.compute_closest_points(tensor(vtx),nthreads=1);surf=query['points'].numpy()
    near=np.linalg.norm(surf-vtx,axis=1)<.0035
    if 'radial' in m:near&=(surf@m['radial']>=m['gate_r'])&(abs(surf@m['up']-m['gate_z'])<=m['half_z'])
    elif m['intent'] in ('cup_handle','jug_handle'):
        near&=np.linalg.norm(surf[:,None]-m['points'][None],axis=2).min(1)<.018
    elif m['intent'] in ('shaft','stem','brush_or_tube','utensil_grip'):
        # Thin handles have several usable axial bands. Permit travel along the material
        # axis and exclude utensil heads and stem tips, as measured on the selected band.
        delta=surf[:,None]-m['points'][None];near&=np.linalg.norm(delta,axis=2).min(1)<.034
    else:return None
    split=np.cumsum([len(a) for a in sk.tip])[:-1];hits=[np.count_nonzero(a)>=3 for a in np.split(near,split)]
    return hits[0] and any(hits[1:])

def audit_part(job):
    k,v=job;dest=HERE/'parts'/v/(k+'.json');out=[]
    src=(Path(specs[k]['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/k/'worker.npz')
    if not src.exists():return
    sig=sha(src)
    if dest.exists() and read(dest).get('schema')==3 and read(dest)['worker']==sig and not any('error' in e for e in read(dest)['events']):return
    row=specs[k];z=np.load(src);g=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(row['input'],key=k))
    for j,e in enumerate(row['windows']):
        if not contact_intent(k,e.get('object','')):continue
        try:
            m=patch(k,j);target=target_for(geo,e,z);sk=skins[e['side'][0].upper()];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
            hits=[near_target(k,v,j,sk.points(g[f]),*target(f),sk,m) for f in range(a,b)]
            out.append(dict(event=j,kind=m['kind'],frames=b-a,witness_frames=sum(bool(vv) for vv in hits) if hits[0] is not None else None,targets_m=m['points'].tolist()))
        except Exception as ex:out.append(dict(event=j,error=str(ex)))
    dest.parent.mkdir(exist_ok=True,parents=True);dest.write_text(json.dumps(dict(key=k,variant=v,worker=sig,events=out,schema=3)))
if __name__=='__main__':
    jobs=[(k,v) for k,r in plan.items() if not r['freeze'] and any(contact_intent(k,e.get('object','')) for e in specs[k]['windows']) for v in (r['variant'],'overnight_surface','overnight_material','overnight_contact','overnight_polish','overnight_affordance')]
    with ProcessPoolExecutor(4) as pool:list(pool.map(audit_part,jobs))
