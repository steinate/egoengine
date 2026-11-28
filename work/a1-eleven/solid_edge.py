"""Search the whole authored moving door for two opposed, separated contact surfaces."""
from fit_surface import *
for k in jobs:
    r=next(r for r in rows if r['key']==k);m=r['config']['views'][r['recorded_view']]['input'];e=r['config']['interaction_windows'][0];geom=Geometry(run,dict(m,key=k));sc,inv=surface(geom,e);T=np.linalg.inv(inv)
    src=Path(m['original']);st=Usd.Stage.Open(m['stage']);prim=st.GetPrimAtPath(next(p for p in read(src/'scene-check.json')['object_matrix_max_abs'] if 'contact_link' in p));X=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
    offer=triangles(prim)@X[:3,:3].T;norm=unit(np.cross(offer[:,1]-offer[:,0],offer[:,2]-offer[:,0]));grid=np.arange(.03,1,.075);pts=[];ns=[]
    for x in grid:
        for y in grid[grid<1-x]:
            pts.extend((1-x-y)*offer[:,0]+x*offer[:,1]+y*offer[:,2]);ns.extend(norm)
    pts=np.array(pts);ns=np.array(ns);opts=[]
    for sign in (-1,1):
        d=ns*sign;start=pts+d*.001;ans=sc.cast_rays(tensor(np.c_[start,d]),nthreads=1);dist=ans['t_hit'].numpy();other=ans['primitive_normals'].numpy()
        good=np.flatnonzero((dist>.003)&(dist<.084)&(abs((other*d).sum(1))>.8));mids=pts[good]+.5*(dist[good,None]+.001)*d[good]
        opts.extend(np.c_[mids,d[good],(dist[good,None]+.001)].tolist())
    z=np.load(root/'smooth'/k/'worker.npz');gg=fk(z['local'],prior['parents'],z['world_transform']);a=e['start'];b=e['end_exclusive'];cam=np.load(run/'a1-camera-release/published'/k/r['recorded_view']/'extrinsics.npz')
    C=cam['T_camera_cv_from_world'][a]@T[a];K=cam['K_fx_fy_cx_cy'][a];result=dict(total=len(pts),opposed_separated_pairs=len(opts));coords=np.asarray(opts)
    if len(opts):
        cp=coords[:,:3]@C[:3,:3].T+C[:3,3];uv=cp[:,:2]/cp[:,2:]*K[:2]+K[2:];result['in_camera']=int(((uv>[0,0])&(uv<[640,360])).all(1).sum());result['separation_range_mm']=(np.array([coords[:,6].min(),coords[:,6].max()])*1000).tolist()
    (root/(k+'.whole-door.json')).write_text(json.dumps(result));np.save(root/(k+'.whole-door.npy'),coords);print(result)
