"""Place a fixed level camera normal to the actual episode tabletop, facing the Worker."""
from pathlib import Path
import json,sys
import numpy as np
root=Path(__file__).resolve().parent
run=root.parent
sys.path[:0]=[str(run/"a1-joint-replan/code"),str(run/"a1-sort-posture")]
import hashlib,os
from joints import Rig
def read(p):return json.loads(p.read_text())
def write(p,x):q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=1));q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(x):return x/np.linalg.norm(x)
def prepare(k,fixture,h,raised=False,standoff=2.55,trial=None):
 archive=run/'a1-body-contact/registered/current'/k
 src=archive if (archive/'config.json').exists() else run/'a1-slim/published'/k
 cfg=read(src/'config.json');old=cfg['views']['front']
 dr=(root/trial if trial else root/'raised' if raised else root)/'review/front'/k;dr.mkdir(parents=True,exist_ok=True)
 motion=src/'worker.npz';assert sha(motion)==cfg['motion']['sha256']
 m=dict(old['input'],worker=str(motion.resolve()),worker_sha256=sha(motion))
 g0=np.load(motion);g=h.fk(g0['local'],g0['world_transform']);P=g[:,:,:3,3];n=len(g)
 C=np.array(fixture['corners']);up=np.array([0.,0.,1.]);height=C[:,2].mean()
 shoulders=P[0,[h.idx('L_Upperarm'),h.idx('R_Upperarm')]];body=unit(np.cross(up,shoulders[1]-shoulders[0]))
 edges=np.roll(C,-1,axis=0)-C;edges=np.array([unit(v) for v in edges]);normals=np.cross(up,edges)
 toward=normals[np.argmax(normals@body)];ray=-toward;right=unit(np.cross(ray,up));basis=np.stack([right,-up,ray],axis=1)
 ids=[j for j,s in enumerate(h.names) if any(x in s for x in ('Thumb','Index','Mid','Ring','Pinky','Forearm','Upperarm','Hand')) and 'Toe' not in s]
 hands=P[:,[h.idx('L_Hand'),h.idx('R_Hand')]].reshape(-1,3)
 head=P[:,h.idx('Head')]+[0,0,.17]
 center=np.median(hands,axis=0);center[:2]=(center[:2]+shoulders.mean(0)[:2]+C.mean(0)[:2])/3
 center[2]=height
 # Frame the working section of a long surface and both sides of the manipulation.
 uv=(C-center)@np.stack([right,toward],1)
 u=np.clip([uv[:,0].min(),uv[:,0].max()],-.68,.68);v=np.clip([uv[:,1].min(),uv[:,1].max()],-.55,.55)
 footprint=np.array([center+right*i+toward*j for i in u for j in v])
 pts=np.vstack([P[:,ids].reshape(-1,3),head,footprint])
 pos=center+toward*standoff;pos[2]=max(height+.56,np.percentile(head[:,2],95)-.15)
 if raised:pos[2]=height+1.64
 xyz=(pts-pos)@basis
 assert xyz[:,2].min()>.18
 ab=xyz[:,:2]/xyz[:,2:3];lo=ab.min(0);hi=ab.max(0)
 focal=min(585/(hi-lo)[0],300/(hi-lo)[1],780,303/max(abs((hi+lo)[1]/2),1e-8));principal=np.array([320.,180.])-focal*(lo+hi)/2
 # A shifted sensor centres the work without tilting the optical axis.
 K=np.r_[focal,focal,principal]
 T=np.eye(4);T[:3,:3]=basis;T[:3,3]=pos
 source=cfg['default_view'];cal=dict(np.load(run/'a1-slim/published'/k/'views'/source/'extrinsics.npz'));off=np.repeat(T[None],n,axis=0)
 cal.update(T_world_from_camera_cv=off,T_camera_cv_from_world=np.linalg.inv(off),T_world_from_camera_usd=off@np.diag([1.,-1.,-1.,1.]),K_fx_fy_cx_cy=np.tile(K,(n,1)))
 np.savez_compressed(dr/'extrinsics.npz',**cal)
 pix=ab*K[:2]+K[2:]
 saw=(C-pos)@basis;pixC=saw[:,:2]/saw[:,2:]*K[:2]+K[2:]
 chosen=int(np.argmax(np.abs(edges@right)));horiz=abs(float(pixC[(chosen+1)%4,1]-pixC[chosen,1]))
 assert horiz<1e-5 and abs(ray[2])<1e-12 and abs(right[2])<1e-12 and np.linalg.det(basis)>.99999
 m.update(K=K.tolist(),camera_source='Fixed level camera normal to measured tabletop edge',first_camera_to_world_cv=T.tolist(),idle_release_renderer=True)
 write(dr/'framing.json',dict(worker_sha256=sha(motion),rendered_worker_sha256=sha(motion),source_camera_sha256=cfg['views'][source]['camera_sha256'],frames=n,pitch_deg=0,roll_deg=0,front_alignment=float(np.max(normals@toward)),worker_facing_alignment=float(toward@body),subject='head, elbows, hands and tabletop',standoff_m=standoff,camera_height_above_table_m=float(pos[2]-height),table_source=fixture['source'],world_corners=C.tolist(),table_edge_vertical_difference_px=horiz,min_depth_m=float(xyz[:,2].min()),pixel_bounds=np.r_[pix.min(0),pix.max(0)].tolist()))
 write(dr/'input.json',m)
if __name__=='__main__':
 h=Rig(run);data=read(root/'tables.json')
 if '--recovery' in sys.argv:
  k='recovery_pick_objects_right_arm'
  for distance in (1.1,1.4,1.7,1.9):prepare(k,data[k],h,standoff=distance,trial='recovery-'+str(distance))
  sys.exit(0)
 for k,fixture in data.items():
  if '--raised' in sys.argv:
   if 'microwave' in k or 'storagefurniture' in k:prepare(k,fixture,h,True)
  else:prepare(k,fixture,h)
 print('Prepared',len(data),flush=True)
