"""Per-finger evidence in each calibrated image, including occlusion by the fixed shell and the hand itself."""
from fit_surface import *
k='heat_the_food_in_the_microwave';r=next(r for r in rows if r['key']==k);m=r['config']['views']['tasks']['input'];cfg=read(root/'smooth'/k/'config.json');z=np.load(root/'smooth'/k/'worker.npz');g=fk(z['local'],prior['parents'],z['world_transform'])
e=next(e for e in r['config']['interaction_windows'] if e.get('link')=='food');sc,inv=surface(Geometry(run,dict(m,key=k)),e);shell,ht=shell_geometry(m)
sk=Skin(run/'a1-slender-grip/skin-R.npz',prior,'R');faces=np.load(run/'a1-slender-grip/skin-R.npz')['tri'];out={}
views={v:np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz') for v in ('tasks','front')}
for f in [110,116,125,135,141,145,165,185,201,209,215,221,225,235,245,251,261,270]:
    w=sk.points(g[f])*.001;htree=objtree(w,faces);p=w@inv[f,:3,:3].T+inv[f,:3,3];dist=sc.compute_distance(tensor(p),nthreads=1).numpy()*1000
    result={}
    for view,cam in views.items():
        tc=cam['T_camera_cv_from_world'][f];kk=cam['K_fx_fy_cx_cy'][f];eye=cam['T_world_from_camera_cv'][f,:3,3]
        cv=w@tc[:3,:3].T+tc[:3,3];uv=cv[:,:2]/cv[:,2:]*kk[:2]+kk[2:];inside=(uv>=0).all(1)&(uv[:,0]<640)&(uv[:,1]<360)&(cv[:,2]>0)
        delta=w-eye;direc=unit(delta);length=np.linalg.norm(delta,axis=1)
        visible=inside.copy()
        for mesh,t in [(shell,ht[f]),(sc,inv[f]),(htree,np.eye(4))]:
            o=eye@t[:3,:3].T+t[:3,3];dr=direc@t[:3,:3].T;rays=np.column_stack([np.broadcast_to(o,dr.shape),dr]);hit=mesh.cast_rays(tensor(rays),nthreads=1)['t_hit'].numpy()
            visible&=hit>=length-.003
        result[view]=[{'gap_mm':round(float(dist[ix].min()),2),'in_frame_surface_samples':int(((dist[ix]<4)&inside[ix]).sum()),'visible_surface_samples':int(((dist[ix]<4)&visible[ix]).sum())} for ix in sk.tip]
    out[f]=result
(root/'contact-sight.json').write_text(json.dumps(out))
for f in (116,141,165,185,215,245):print(f,{v:[a['visible_surface_samples'] for a in z] for v,z in out[f].items()})
