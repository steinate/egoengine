"""Object-relative grasp cache + fixed-body bounded Worker IK. No episode-specific settings."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');D=R/'a1-generic-parcel'
sys.path.insert(0,str(R/'a1-slender-grip'))
from audit import fk,Skin,field_data,hits

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit(x):return x/max(np.linalg.norm(x),1e-12)
def rx(axis,angle):return Rot.from_rotvec(np.asarray(axis)*angle).as_matrix()
def ease(t):
 t=np.clip(t,0,1);return t**3*(10-15*t+6*t*t)
def mix(a,b,t):return a@Rot.from_rotvec(Rot.from_matrix(a.T@b).as_rotvec()*t).as_matrix()
def look(origin,target):
 z=unit(origin-target);x=unit(np.cross([0,0,1],z));m=np.eye(4);m[:3,:3]=np.stack([x,np.cross(z,x),z],1);m[:3,3]=origin;return m

def main(ep):
 started=time.monotonic();rule=json.loads((D/'rule.json').read_text());p=D/'pick_the_package_on_conveyor'/ep
 z=np.load(p/'trajectory.npz');n=len(z['frame_index']);times=z['published_timestamp_s'];dt=float(np.median(np.diff(times)))
 rig=np.load(R/'human41/output/worker-mocap-prior.npz');rest=rig['rest'];parents=rig['parents'];names=[x.split('/')[-1] for x in rig['names']];idx=names.index
 ref=np.load(D/'reference/worker.npz');source_task=json.loads((D/'reference/task.json').read_text());reference_g=fk(ref['local'],parents,ref['world_transform'])
 assert np.allclose(z['package_0/scale'],1), 'Asset-scale cache miss; reject rather than stretch native hand'
 obj=np.repeat(np.eye(4)[None],n,0);obj[:,:3,3]=z['package_0/translation'];obj[:,:3,:3]=Rot.from_quat(z['package_0/orientation'][:,[1,2,3,0]]).as_matrix()
 field=R/'a1-hoi-quality/pick_the_package_on_conveyor/objects/package_0/field.npz';refT,sd=field_data(field)
 sk=Skin(R/'a1-slender-grip/skin-L.npz',rig,'L')
 # Cache a single native grasp from the accepted reference, never its full trajectory.
 event=source_task['events'][0];s=event['side'];assert s=='L'
 hold=np.arange(event['start'],event['end_exclusive']);w=idx(s+'_Hand');u=idx(s+'_Upperarm');e=idx(s+'_Forearm');cl=parents[u]
 relative=np.linalg.inv(refT[hold])@reference_g[hold,w]
 score=np.linalg.norm(relative[:,:3,3]-np.median(relative[:,:3,3],axis=0),axis=1)
 donor=int(hold[np.argmin(score)]);H=np.linalg.inv(refT[donor])@reference_g[donor,w]
 fingers=np.array([idx(s+'_'+d+str(k)) for d in ['Thumb','Index','Mid','Ring','Pinky'] for k in [1,2,3]])
 grip=ref['local'][donor,fingers,:3,:3];open_shape=ref['local'][0,fingers,:3,:3]
 # Select the demonstrated operating hand from gripper transitions, not a copied frame index.
 windows={}
 for side in ['left','right']:
  q=z['states.'+side+'_gripper.position'].ravel();edges=np.where(np.diff(np.r_[0,q<rule['timing']['gripper_threshold_m'],0].astype(int)))[0].reshape(-1,2)
  windows[side]=[(int(a),int(b)) for a,b in edges if (b-a)*dt>=rule['timing']['minimum_closed_s']]
 assert len(windows['left'])==1 and not windows['right'],'Unsupported contact sequence; no silent fallback'
 close,end=windows['left'][0];height=obj[:,2,3];reference_height=float(np.median(height[max(0,close-60):close]))
 rises=np.flatnonzero((np.arange(n)>=max(0,close-20))&(height>reference_height+rule['timing']['lift_threshold_m']))
 lift=int(rises[0]) if len(rises) else close
 contact=max(0,min(close,lift)-round(rule['timing']['contact_lead_s']/dt));start=max(0,contact-round(rule['timing']['approach_s']/dt))
 target=obj@H
 base=ref['local'][0].astype(float).copy();W=ref['world_transform'].astype(float).copy();G0=fk(base[None],parents,W)[0]
 # Start with accepted upright body shape, but choose a new constant position from the new sweep.
 shift=np.median(target[contact:end,:3,3],axis=0)-np.median(reference_g[hold,w,:3,3],axis=0)
 baseW=W.copy();baseW[:3,3]+=shift
 low=np.deg2rad([-165]*3+[30,-50,-30,-15]);high=np.deg2rad([165]*3+[130,50,30,15])
 fore_axis=unit(rest[w,:3,3]);sign=-1
 def chain(q,parent):
  aa=rest[u].copy();bb=rest[e].copy();cc=rest[w].copy()
  aa[:3,:3]=rest[u,:3,:3]@Rot.from_rotvec(q[:3]).as_matrix()
  bb[:3,:3]=rest[e,:3,:3]@rx([1,0,0],q[3])@rx(fore_axis,q[4])
  cc[:3,:3]=rest[w,:3,:3]@rx([0,0,1],q[5])@rx([1,0,0],q[6])
  g1=parent@aa;g2=g1@bb;g3=g2@cc
  return np.stack([aa,bb,cc]),np.stack([g1,g2,g3])
 qprior=np.r_[Rot.from_matrix(rest[u,:3,:3].T@ref['local'][donor,u,:3,:3]).as_rotvec(),np.deg2rad([80,0,0,0])].clip(low+1e-5,high-1e-5)
 solve=rule['solver']
 def fit(target,parent,q0,prev=None,prev2=None,cap=False):
  S=(parent@rest[u])[:3,3];torso=(parent[:3,3]+[.12,0,-.15])
  def residual(q):
   _,gg=chain(q,parent);E=gg[1,:3,3];hand=gg[2];segment=E+(hand[:3,3]-E)*np.linspace(0,1,7)[:,None]
   # Torso ellipsoid is only a broad phase guard, not a mesh-contact certificate.
   normalized=(segment-torso)/[.18,.14,.30];torso_pen=np.maximum(0,1-np.linalg.norm(normalized,axis=1))
   parts=[(hand[:3,3]-target[:3,3])*solve['position_weight'],Rot.from_matrix(target[:3,:3].T@hand[:3,:3]).as_rotvec()*solve['orientation_weight'],
    [max(0,.005-sign*(E[0]-S[0]))*450,max(0,E[2]-S[2]+.025)*150],torso_pen*35,(q-qprior)*.15]
   if prev is not None:parts.append((q-prev)*solve['temporal_weight'])
   if prev2 is not None:parts.append((q-2*prev+prev2)*solve['acceleration_weight'])
   return np.concatenate(parts)
  l,h=low.copy(),high.copy()
  if cap and prev is not None:
   step=np.deg2rad(rule['limits_degrees']['per_frame_parameter_change']);l=np.maximum(l,prev-step);h=np.minimum(h,prev+step)
  result=least_squares(residual,np.clip(q0,l+1e-6,h-1e-6),bounds=(l,h),max_nfev=solve['max_nfev'],ftol=1e-5)
  return result
 # A bounded, deterministic stance search, shared by every episode.
 keys=np.unique(np.linspace(contact,end-1,4).astype(int));best=None
 for dx in [-.06,0,.06]:
  for dy in [-.08,0,.08]:
   for dz in [-.06,0,.06]:
    ww=baseW.copy();ww[:3,3]+=[dx,dy,dz];gg=fk(base[None],parents,ww)[0];parent=gg[cl];q=qprior.copy();cost=0
    for f in keys:
     sol=fit(target[f],parent,q);q=sol.x;cost+=sol.cost
    cost+=20*(dx*dx+dy*dy+dz*dz)
    if best is None or cost<best[0]:best=(cost,ww.copy())
 W=best[1];g0=fk(base[None],parents,W)[0];parent=g0[cl];idle=g0[w].copy()
 desired=target.copy();closing=np.zeros(n)
 for f in range(n):
  blend=ease((f-start)/max(1,contact-start));desired[f,:3,3]=idle[:3,3]*(1-blend)+target[f,:3,3]*blend
  desired[f,:3,3]+=[0,0,.055*np.sin(np.pi*blend)**2]
  desired[f,:3,:3]=mix(idle[:3,:3],target[f,:3,:3],blend)
  closing[f]=ease((f-(contact-round(rule['timing']['closing_s']/dt)))/max(1,round(rule['timing']['closing_s']/dt)))
 x=np.repeat(base[None],n,0);qs=[];errors=[];angles=[];q=qprior.copy();prev2=None
 for f in range(n):
  sol=fit(desired[f],parent,q,q if f else None,prev2,cap=f>0);prev2=q.copy();q=sol.x
  loc,gg=chain(q,parent);x[f,[u,e,w]]=loc
  for j in range(len(fingers)):x[f,fingers[j],:3,:3]=mix(open_shape[j],grip[j],closing[f])
  # Distribute forearm twist through native supporting bones (mesh and skeleton must agree).
  for suffix,amount in [('ForearmTwist01',.0),('ForearmTwist02',.5)]:
   jj=idx(s+'_'+suffix);x[f,jj,:3,:3]=rest[jj,:3,:3]@rx(fore_axis,q[4]*amount)
  qs.append(q.copy());errors.append(float(np.linalg.norm(gg[-1,:3,3]-desired[f,:3,3])*1000));angles.append(float(Rot.from_matrix(desired[f,:3,:3].T@gg[-1,:3,:3]).magnitude()*180/np.pi))
  if f%100==0:print(ep,'IK',f,n,'wrist mm',round(errors[-1],2),flush=True)
 out=p/'human';out.mkdir(exist_ok=True);gg=fk(x,parents,W)
 center=np.mean(np.vstack([obj[contact:end,:3,3],gg[contact:end,idx('Spine02'),:3,3]]),axis=0)
 front=look(center+[0,1.9,.22],center)
 np.savez_compressed(out/'worker.npz',local=x.astype('float32'),world_transform=W,source_frame=z['frame_index'],time=times,ego=z['camera2env_head'][0],front=front)
 speed=np.linalg.norm(np.diff(gg[:,w,:3,3],axis=0),axis=1)*1000;acc=np.linalg.norm(np.diff(gg[:,w,:3,3],n=2,axis=0),axis=1)*1000
 depth=[];contactdist=[];cross=[]
 for f in range(contact,end):
  v=sk.points(gg[f]);objpoints=(v-obj[f,:3,3]*1000)@obj[f,:3,:3];dist=sd(objpoints)
  depth.append(float(max(0,-dist.min())));contactdist.append([float(np.sort(abs(dist[t]))[:min(5,len(t))].mean()) for t in sk.tip])
 # Collision on each distinct closing shape: full native meshes, all digit pairs.
 for f in np.unique(np.r_[np.linspace(start,contact,14).astype(int),contact,end-1]):
  v=sk.points(gg[f]);count=sum(hits(v[a],v[b]) for i,a in enumerate(sk.faces) for b in sk.faces[i+1:]);cross.append({'frame':int(f),'triangle_intersections':count})
 qa={'hold_wrist_error_max_mm':max(errors[contact:end]),'hold_orientation_error_max_deg':max(angles[contact:end]),'hand_object_max_penetration_mm':max(depth),'finger_tip_surface_distance_p95_mm':np.percentile(contactdist,95,axis=0).tolist(),'sampled_finger_crossings':cross,'wrist_step_max_mm':float(speed.max()),'wrist_acceleration_max_mm_frame2':float(acc.max()),'elbow_step_max_mm':float(np.linalg.norm(np.diff(gg[:,e,:3,3],axis=0),axis=1).max()*1000),'body_translation_range_m':[0,0,0]}
 qa['passed_geometry_subset']=qa['hold_wrist_error_max_mm']<=4 and qa['hold_orientation_error_max_deg']<=5 and qa['hand_object_max_penetration_mm']<=4 and not any(q['triangle_intersections'] for q in cross) and qa['wrist_step_max_mm']<=42 and qa['wrist_acceleration_max_mm_frame2']<=14 and qa['elbow_step_max_mm']<=8
 cfg={'task':rule['task'],'episode':ep,'rule_sha256':sha(D/'rule.json'),'solver_sha256':sha(__file__),'reference_sha256':sha(D/'reference/worker.npz'),'trajectory_sha256':sha(p/'trajectory.npz'),'worker_sha256':sha(out/'worker.npz'),'events':{'side':'L','approach_start':start,'closure_detected':close,'lift_detected':lift,'contact_established_by':contact,'end_exclusive':end},'grasp_prior_frame':donor,'object_from_hand':H.tolist(),'joint_parameters_rad':np.asarray(qs).tolist(),'world_transform':W.tolist(),'qa':qa,'solve_seconds':time.monotonic()-started,'physics_test':'not_run','acceptance':'diagnostic_candidate_not_approved'}
 (out/'config.json').write_text(json.dumps(cfg,indent=2));print('DONE',ep,cfg['solve_seconds'],qa,flush=True)
 for view,T in [('ego',z['camera2env_head']),('front',np.repeat(front[None],n,0))]:
  vp=out/view;vp.mkdir(exist_ok=True);K=z['K_head'];intr=np.tile([K[0,0],K[1,1],K[0,2],K[1,2]],(n,1)) if view=='ego' else np.tile([450,450,320,180],(n,1))
  np.savez_compressed(vp/'extrinsics.npz',T_world_from_camera_usd=T,T_world_from_camera_cv=T@np.diag([1,-1,-1,1]),K_fx_fy_cx_cy=intr,timestamp_s=times)
  src=json.loads((p/'episode.json').read_text());meta={'key':rule['task'],'frames':n,'worker':str(out/'worker.npz'),'worker_sha256':cfg['worker_sha256'],'stage':str(p/'replay.usdc'),'layout':None,'original':str(p),'robot':src['release_video'],'full_body':view=='front','video':src['published_head']}
  (vp/'input.json').write_text(json.dumps(meta))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('episodes',nargs='+');args=parser.parse_args()
 for ep in args.episodes:main(ep)
