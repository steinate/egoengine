"""Intersect actual two-camera sightlines along the authored free flange with the fixed housing."""
from fit_surface import *
k='open_the_microwave_left_arm_part1';row=next(r for r in rows if r['key']==k);meta=row['config']['views']['tasks']['input'];base=run/'a1-contact-refit-v93';mesh=np.load(base/'authored-frame.npz');T=mesh['target_to_world'];A=mesh['basis'];h=mesh['hinge'];shell,H=shell_geometry(meta)
z=np.arange(0.,-222.,-1);offsets=np.array([[0,0],[0,4],[0,-4],[5,0],[-5,0],[12,0],[-12,0],[0,12],[0,-12]])
points=(np.tile([250.,4.,0.],(len(z),len(offsets),1))+np.concatenate((np.broadcast_to(offsets,(len(z),*offsets.shape)),np.broadcast_to(z[:,None,None],(len(z),len(offsets),1))),axis=2))*.001@A+h
res={};fr=np.arange(88,242)
for view in ('tasks','front'):
    c=np.load(run/'a1-camera-release/published'/k/view/'extrinsics.npz');stat=[];coords=[]
    for f in fr:
        wp=points@T[f,:3,:3].T+T[f,:3,3];C=c['T_camera_cv_from_world'][f];K=c['K_fx_fy_cx_cy'][f];q=wp@C[:3,:3].T+C[:3,3];uv=q[:,:,:2]/q[:,:,2:]*K[:2]+K[2:]
        eye=c['T_world_from_camera_cv'][f,:3,3];dirs=wp-eye;dist=np.linalg.norm(dirs,axis=2);dirs/=dist[:,:,None]
        O=H[f,:3,:3]@eye+H[f,:3,3];D=dirs@H[f,:3,:3].T;rr=np.concatenate([np.broadcast_to(O,D.shape),D],2)
        hit=shell.cast_rays(tensor(rr),nthreads=1)['t_hit'].numpy()
        ok=(q[:,:,2]>0)&(uv[:,:,0]>=0)&(uv[:,:,0]<640)&(uv[:,:,1]>=0)&(uv[:,:,1]<360)&(hit>=dist-.002)
        stat.append(ok);coords.append(uv)
    res[view]=np.stack(stat);res[view+'_uv']=np.stack(coords)
def levels(x):return [(int(z[a]),int(z[b])) for a,b in runs(x,np.arange(len(z)))]
for view in ('tasks','front'):
    mask=res[view].any(2);print(view,'F88,235,241',[(f,levels(mask[f-88])) for f in (88,235,241)],'all',levels(mask.all(0)))
both=res['tasks'].any(2)&res['front'].any(2);print('dual,any sample within 12mm,all frames',levels(both.all(0)));print('best',both.sum(0).max(),'/',len(fr),'at z',z[both.sum(0).argmax()]);record={'first_frame':88,'last_frame':241,'levels_mm':z.tolist(),'visible_both_frame_counts':both.sum(0).tolist(),'dual_ranges_per_frame':[levels(B) for B in both],'camera_hashes':{v:sha(run/'a1-camera-release/published'/k/v/'extrinsics.npz') for v in ('tasks','front')}}
(root/'free-rim-sight.json').write_text(json.dumps(record));np.savez_compressed(root/'free-rim-sight.npz',**res)
