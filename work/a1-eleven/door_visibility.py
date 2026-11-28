"""Independent material visibility with the complete authored occluding shell and the same source camera."""
from fit_surface import *
for k in jobs:
 r=next(r for r in rows if r['key']==k);v=r['recorded_view'];m=r['config']['views'][v]['input'];geo=Geometry(run,dict(m,key=k));e=r['config']['interaction_windows'][0];sc,inv=surface(geo,e);house,H=shell_geometry(m);T=np.linalg.inv(inv);a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
 cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz')
 rel=np.linalg.inv(T[0])@T;f=int(np.argmax(Rotation.from_matrix(rel[:,:3,:3]).magnitude()));M=rel[f];axis=unit(Rotation.from_matrix(M[:3,:3]).as_rotvec());hc=np.linalg.lstsq(np.vstack([np.eye(3)-M[:3,:3],axis]),np.r_[M[:3,3],0.],rcond=None)[0]
 xx,yy=np.meshgrid(np.arange(1,640,3),np.arange(1,360,3));uv=np.c_[xx.ravel(),yy.ravel()]
 result=[];points=[]
 for f in list(np.arange(a,b,6))+[b-1]:
    f=int(f);c=cam['T_world_from_camera_cv'][f];K=cam['K_fx_fy_cx_cy'][f];eye=c[:3,3];ray=np.c_[(uv-K[2:])/K[:2],np.ones(len(uv))]@c[:3,:3].T
    def cast(sc,U):
        o=U[:3,:3]@eye+U[:3,3];d=ray@U[:3,:3].T;res=sc.cast_rays(tensor(np.c_[np.broadcast_to(o,d.shape),d]),nthreads=1);return res['t_hit'].numpy(),o,d,res
    to,o,d,hit=cast(sc,inv[f]);th=cast(house,H[f])[0];vis=np.isfinite(to)&(to<th-.001);ii=np.flatnonzero(vis);wp=o+d[ii]*to[ii,None];dist=np.linalg.norm(np.cross(wp-hc,axis),axis=1) if len(wp) else np.empty(0)
    sel=ii[dist>.09];box=np.r_[uv[sel].min(0),uv[sel].max(0)].tolist() if len(sel) else None
    result.append({'frame':f,'target_pixels_sampled':int(np.isfinite(to).sum()),'visible':len(ii),'visible_beyond_9cm_from_hinge':len(sel),'visible_bbox_xyxy':box})
    if len(ii):
        normal=hit['primitive_normals'].numpy()[ii];normal*=np.where((normal*d[ii]).sum(1)<0,1,-1)[:,None]
        points.append(np.c_[wp,normal,uv[ii],dist])
 (root/(k+'.visibility.json')).write_text(json.dumps(result));np.save(root/(k+'.visible.npy'),np.concatenate(points) if points else np.zeros((0,9)))
 print(k,result[:2],result[-1])
