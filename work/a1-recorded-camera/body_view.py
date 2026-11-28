from pathlib import Path
import json,numpy as np,sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'a1-layout'))
from prepare import h,fk
stats={}
for f in sorted((root/'tasks').glob('*/input.json')):
 m=json.loads(f.read_text());d=np.load(m['worker']);t=np.load(f.parent/'extrinsics.npz')
 i=np.unique(np.linspace(0,m['frames']-1,9).astype(int));g=fk(d['local'][i],d['world_transform'])
 head=g[:,:,:3,3][:,[h.idx('L_Eye'),h.idx('R_Eye')]].mean(1)
 cs=t['T_camera_cv_from_world'][i];C=t['T_world_from_camera_cv'][i,:3,3];K=t['K_fx_fy_cx_cy'][i]
 dist=np.linalg.norm(head-C,axis=1)
 v=g[:,:,:,3][:,[h.idx('L_Upperarm'),h.idx('R_Upperarm'),h.idx('NeckTwist01'),h.idx('Hip')]]
 q=np.einsum('nij,nkj->nki',cs,v);uv=q[:,:,:2]/(1e-10+q[:,:,2:3])*K[:,None,:2]+K[:,None,2:]
 visible=(q[:,:,2]>.12)&(uv[:,:,0]>4)&(uv[:,:,0]<636)&(uv[:,:,1]>4)&(uv[:,:,1]<356)
 full=bool(dist.min()>.36 and np.any(visible[:,:3]))
 stats[m['key']]={'full_body':full,'eye_alternate':m['key'] in ('watering_plants_left_arm','watering_plants_right_arm','pour_redwine_left_arm','pour_redwine_right_arm'),'eye_distance_m':float(np.median(dist)),'upper_body_in_frame':float(np.max(visible[:,:3].mean(0)))}
(root/'body-view.json').write_text(json.dumps(stats,indent=1))
for k,r in stats.items():
 if r['full_body']:print(k,round(r['eye_distance_m'],2))
