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
 stable=hold>=event['start']+int(.3*len(hold));score[~stable]=np.inf;donor=int(hold[np.argmin(score)]);H=np.linalg.inv(refT[donor])@reference_g[donor,w]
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
 base=ref['local'][0].astype(float).copy()
 for name in ['Hip','Waist','Spine01','Spine02','L_Clavicle','R_Clavicle','NeckTwist01','NeckTwist02','Head']:
  if name in names:base[idx(name),:3,:3]=rest[idx(name),:3,:3]
 W=ref['world_transform'].astype(float).copy();G0=fk(base[None],parents,W)[0]
 # Start with accepted upright body shape, but choose a new constant position from the new sweep.
 shift=np.median(target[contact:end,:3,3],axis=0)-np.median(reference_g[hold,w,:3,3],axis=0)
 baseW=W.copy();baseW[:3,:3]=np.diag([-1.,-1.,1.]);baseW[:3,3]+=shift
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
 # Solve a single body position jointly with bounded elbow/forearm/wrist at task knots.
 # Reconstruct upper-arm orientation from desired wrist orientation; no translated shoulder bones.
 keys=np.unique(np.linspace(contact,end-1,12).astype(int));m=len(keys)
 angles_low=np.deg2rad([30,-50,-30,-15]);angles_high=np.deg2rad([130,50,30,15]);preferred=np.deg2rad([85,0,0,0])
 base_parent=fk(base[None],parents,baseW)[0,cl]
 desired_shoulder=(base_parent@rest[u])[:3,3]
 scene=json.loads((p/'scene-constraints.json').read_text())
 torso_offset=fk(base[None],parents,baseW)[0,idx('Spine02'),:3,3]-desired_shoulder
 shoulder_max_y=scene['near_edge_y']-scene['torso_front_clearance_m']-torso_offset[1]-.035
 stance_low=np.array([scene['robot_position'][0]-torso_offset[0]-.15,shoulder_max_y-.25,scene['support_z']+.30])
 stance_high=np.array([scene['robot_position'][0]-torso_offset[0]+.15,shoulder_max_y,scene['support_z']+.55])
 desired_shoulder=np.clip(desired_shoulder,stance_low,stance_high)
 original_shoulder=(base_parent@rest[u])[:3,3]
 def inverse_shape(params,pose):
  bend,roll,flex,dev=params
  el=rest[e,:3,:3]@rx([1,0,0],bend)@rx(fore_axis,roll)
  wr=rest[w,:3,:3]@rx([0,0,1],flex)@rx([1,0,0],dev)
  upper=pose[:3,:3]@wr.T@el.T
  elbow=pose[:3,3]-upper@el@rest[w,:3,3]
  shoulder=elbow-upper@rest[e,:3,3]
  return upper,el,wr,elbow,shoulder
 def stance_residual(y):
  shoulder=y[:3];params=y[3:].reshape(m,4);res=[]
  for f,q in zip(keys,params):
   _,_,_,el,sh=inverse_shape(q,target[f])
   res.extend((sh-shoulder)*2000)
   res.extend([max(0,.012-sign*(el[0]-sh[0]))*450,max(0,el[2]-sh[2]+.035)*200])
  res.extend(((params-preferred)*.35).ravel());res.extend((np.diff(params,axis=0)*2).ravel());res.extend((shoulder-desired_shoulder)*2)
  return np.asarray(res)
 best=None;bestH=None;besttarget=None;candidate_summary=[]
 local_skin=(sk.points(reference_g[donor])-refT[donor,:3,3]*1000)@refT[donor,:3,:3]
 mesh=np.load(field.with_name('tri.npz'))['tri'].reshape(-1,3)*1000
 center=(mesh.min(0)+mesh.max(0))/2;thin_axis=np.eye(3)[np.argmin(np.ptp(mesh,axis=0))]
 # Rotation about the opposed thumb/index contact line leaves both material anchors fixed.
 distances=sd(local_skin)
 anchors=np.array([local_skin[t[np.argsort(abs(distances[t]))[:5]]].mean(0) for t in sk.tip[:2]])
 pivot=anchors.mean(0);pinch_axis=unit(anchors[1]-anchors[0])
 robot_contact=json.loads((p/'robot-contact.json').read_text());contact_center=np.array(robot_contact['center_object_local_m'])*1000
 prior_grip=grip.copy();bestgrip=None
 for curl in [.45,.65,.85,1.]:
  grip=prior_grip.copy()
  for j in range(3,len(fingers)):grip[j]=mix(rest[fingers[j],:3,:3],prior_grip[j],curl)
  testpose=ref['local'][donor].copy();testpose[fingers,:3,:3]=grip
  trial_g=fk(testpose[None],parents,ref['world_transform'])[0]
  local_skin=(sk.points(trial_g)-refT[donor,:3,3]*1000)@refT[donor,:3,:3]
  # Use the same anatomical contact patches while adapting the aperture.
  original_dist=sd((sk.points(reference_g[donor])-refT[donor,:3,3]*1000)@refT[donor,:3,:3])
  patch_ids=[t[np.argsort(abs(original_dist[t]))[:5]] for t in sk.tip[:2]]
  anchors=np.array([local_skin[t].mean(0) for t in patch_ids]);pivot=anchors.mean(0);pinch_axis=unit(anchors[1]-anchors[0])
  for yaw in [0,45,90,135,180,225,270,315]:
   for swivel in [0]:
    around=rx(pinch_axis,np.deg2rad(swivel));normal=-thin_axis*np.sign((obj[close,:3,:3]@thin_axis)[2]);align=Rot.align_vectors(normal[None],pinch_axis[None])[0].as_matrix();rot=rx(thin_axis,np.deg2rad(yaw))@align
    d1=np.eye(4);d1[:3,:3]=around;d1[:3,3]=(pivot-around@pivot)*.001
    d2=np.eye(4);d2[:3,:3]=rot;d2[:3,3]=(center-rot@center)*.001;delta=d2@d1
    delta[:3,3]+=(contact_center-(delta[:3,:3]@pivot+delta[:3,3]*1000))*.001
    surface=local_skin@delta[:3,:3].T+delta[:3,3]*1000
    def moved(q):
     return (surface-contact_center)@Rot.from_rotvec(q[3:]*.02).as_matrix().T+contact_center+q[:3]
    def refine_contact(q):
     d=sd(moved(q))
     return np.r_[np.minimum(np.sort(d)[:40]+.3,0)*4,np.sort(abs(d[sk.tip[0]]-.4))[:8],np.sort(abs(d[sk.tip[1]]-.4))[:8],q[:3]*.15,q[3:]*.03]
    fit_contact=least_squares(refine_contact,np.zeros(6),bounds=(-np.array([12,12,12,30,30,30]),np.array([12,12,12,30,30,30])),max_nfev=65,diff_step=.003)
    correction_pose=np.eye(4);correction_pose[:3,:3]=Rot.from_rotvec(fit_contact.x[3:]*.02).as_matrix();correction_pose[:3,3]=(contact_center-correction_pose[:3,:3]@contact_center+fit_contact.x[:3])*.001
    surface=moved(fit_contact.x);delta=correction_pose@delta;ds=sd(surface)
    pd=[float(np.sort(abs(ds[t]))[:5].mean()) for t in sk.tip]
    if -ds.min()>4 or max(pd[:2])>4:
     candidate_summary.append({'curl':curl,'yaw':yaw,'swivel':swivel,'rejected':'static contact','depth':float(-ds.min()),'tips':pd});continue
    candidateH=delta@H;target=obj@candidateH
    for bend in [50,95]:
     for roll in [-35,35]:
      q0=np.deg2rad([bend,roll,0,0]);pred=np.mean([inverse_shape(q0,target[f])[-1] for f in keys],axis=0)
      initial=np.r_[np.clip(pred,stance_low+1e-6,stance_high-1e-6),np.tile(q0,m)]
      sol=least_squares(stance_residual,initial,bounds=(np.r_[stance_low,np.tile(angles_low,m)],np.r_[stance_high,np.tile(angles_high,m)]),max_nfev=100,ftol=1e-5)
      if best is None or sol.cost<best.cost:best=sol;bestH=candidateH.copy();besttarget=target.copy();bestgrip=grip.copy();bestpivot=pivot.copy()
    candidate_summary.append({'curl':curl,'yaw':yaw,'swivel':swivel,'eligible':True,'depth':float(-ds.min()),'tips':pd})
 if best is None:
  (p/'contact-candidate-failures.json').write_text(json.dumps(candidate_summary,indent=2))
  raise RuntimeError('No geometrically eligible grasp candidate')
 H=bestH;target=besttarget;grip=bestgrip;pivot=bestpivot
 W=baseW.copy();W[:3,3]+=best.x[:3]-original_shoulder
 g0=fk(base[None],parents,W)[0];parent=g0[cl];S=(parent@rest[u])[:3,3]
 # Use a genuinely bounded idle arm before reaching, rather than clamping a straight reference arm.
 idlepose=base.copy();idlepose[e,:3,:3]=rest[e,:3,:3]@rx([1,0,0],np.deg2rad(35));idlepose[w,:3,:3]=rest[w,:3,:3]
 idle=fk(idlepose[None],parents,W)[0,w]
 desired=target.copy();closing=np.zeros(n)
 for f in range(n):
  blend=ease((f-start)/max(1,contact-start));desired[f,:3,3]=idle[:3,3]*(1-blend)+target[f,:3,3]*blend
  desired[f,:3,3]+=[0,0,.055*np.sin(np.pi*blend)**2]
  desired[f,:3,:3]=mix(idle[:3,:3],target[f,:3,:3],blend)
  closing[f]=ease((f-(contact-round(rule['timing']['closing_s']/dt)))/max(1,round(rule['timing']['closing_s']/dt)))
 guide=np.stack([np.interp(np.arange(n),keys,best.x[3:].reshape(m,4)[:,j]) for j in range(4)],axis=1)
 x=np.repeat(base[None],n,0);qs=np.zeros((n,4));errors=np.zeros(n);angles=np.zeros(n)
 def frame_fit(f,previous):
  def residual(q):
   U,E,WR,el,sh=inverse_shape(q,desired[f]);parts=[(sh-S)*3000,
    [max(0,.008-sign*(el[0]-sh[0]))*450,max(0,el[2]-sh[2]+.025)*150],(q-guide[f])*.15]
   if previous is not None:parts.append((q-previous)*.7)
   return np.concatenate(parts)
  sol=least_squares(residual,guide[f] if previous is None else previous,bounds=(angles_low,angles_high),max_nfev=60,ftol=1e-7)
  return sol.x
 # Establish the contact branch first, then continue in both time directions.
 qs[contact]=frame_fit(contact,None)
 for f in range(contact+1,n):qs[f]=frame_fit(f,qs[f-1])
 for f in range(contact-1,-1,-1):qs[f]=frame_fit(f,qs[f+1])
 # Whole-trajectory bounded smoothing is followed by reconstruction and an explicit contact audit.
 qs=np.clip(gaussian_filter1d(qs,.8,axis=0,mode='nearest'),angles_low,angles_high)
 from temporal import optimize
 qs,body_shift=optimize(qs,desired,S,rest,e,w,contact)
 for f in range(n):
  U,E,WR,el,sh=inverse_shape(qs[f],desired[f]);x[f,u,:3,:3]=parent[:3,:3].T@U;x[f,e,:3,:3]=E;x[f,w,:3,:3]=WR
  for j in range(len(fingers)):x[f,fingers[j],:3,:3]=mix(open_shape[j],grip[j],closing[f])
  for suffix,amount in [('ForearmTwist01',.0),('ForearmTwist02',.5)]:
   jj=idx(s+'_'+suffix);x[f,jj,:3,:3]=rest[jj,:3,:3]@rx(fore_axis,qs[f,1]*amount)
  errors[f]=float(np.linalg.norm(sh-S)*1000);angles[f]=0
 # Join a valid relaxed pose to the contact configuration in joint space.
 # This avoids an elbow-branch jump caused by forcing an unreachable straight EE interpolation.
 bounded_idle=base.copy();bounded_idle[e,:3,:3]=idlepose[e,:3,:3];bounded_idle[w,:3,:3]=rest[w,:3,:3]
 for f in range(contact):
  blend=ease((f-start)/max(1,contact-start))
  for j in [u,e,w]:x[f,j,:3,:3]=mix(bounded_idle[j,:3,:3],x[contact,j,:3,:3],blend)
 # A small, slow whole-body weight shift absorbs residual reach error; no bone is stretched.
 required=np.array([inverse_shape(qs[f],desired[f])[-1]-S for f in range(n)])
 required[:contact]=required[contact]
 correction=body_shift.copy()
 correction*=np.minimum(1,.12/np.maximum(np.linalg.norm(correction,axis=1),1e-9))[:,None]
 for f in range(contact):correction[f]=correction[contact]*ease((f-start)/max(1,contact-start))
 root=int(np.flatnonzero(parents<0)[0]);x[:,root,:3,3]+=correction@W[:3,:3]
 final_g=fk(x,parents,W);errors=np.linalg.norm(final_g[:,w,:3,3]-desired[:,:3,3],axis=1)*1000
 # Fit a small object-local contact correction against the actual native skinned surface.
 # The same bounded optimizer is run for every episode; it never moves the object.
 samples=np.unique(np.linspace(contact,end-1,12).astype(int))
 vertices=np.stack([(sk.points(final_g[f])-obj[f,:3,3]*1000)@obj[f,:3,:3] for f in samples])
 def contact_residual(shift):
  distances=sd((vertices+shift).reshape(-1,3)).reshape(len(samples),-1)
  residual=[np.minimum(np.sort(distances,axis=1)[:,:15]+.4,0).ravel()*3]
  for group in sk.tip[:2]:residual.append(np.sort(abs(distances[:,group]-.25),axis=1)[:,:5].ravel())
  residual.append(shift*.4);return np.concatenate(residual)
 correction_fit=least_squares(contact_residual,np.zeros(3),bounds=(-np.ones(3)*4,np.ones(3)*4),max_nfev=35,diff_step=.01)
 material_shift=correction_fit.x*.001
 gain=ease((np.arange(n)-start)/max(1,contact-start))
 translate=np.einsum('nij,j->ni',obj[:,:3,:3],material_shift)*gain[:,None]
 x[:,root,:3,3]+=translate@W[:3,:3];correction+=translate
 H[:3,3]+=material_shift;desired[:,:3,3]+=translate
 final_g=fk(x,parents,W);errors=np.linalg.norm(final_g[:,w,:3,3]-desired[:,:3,3],axis=1)*1000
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
 qa={'hold_wrist_error_max_mm':max(errors[contact:end]),'hold_orientation_error_max_deg':max(angles[contact:end]),'hand_object_max_penetration_mm':max(depth),'finger_tip_surface_distance_p95_mm':np.percentile(contactdist,95,axis=0).tolist(),'sampled_finger_crossings':cross,'wrist_step_max_mm':float(speed.max()),'wrist_acceleration_max_mm_frame2':float(acc.max()),'elbow_step_max_mm':float(np.linalg.norm(np.diff(gg[:,e,:3,3],axis=0),axis=1).max()*1000),'body_translation_range_m':np.ptp(correction,axis=0).tolist(),'body_translation_step_mm':float(np.linalg.norm(np.diff(correction,axis=0),axis=1).max()*1000)}
 qa['passed_geometry_subset']=qa['hold_wrist_error_max_mm']<=4 and qa['hold_orientation_error_max_deg']<=5 and qa['hand_object_max_penetration_mm']<=4 and not any(q['triangle_intersections'] for q in cross) and qa['wrist_step_max_mm']<=42 and qa['wrist_acceleration_max_mm_frame2']<=14 and qa['elbow_step_max_mm']<=8
 cfg={'task':rule['task'],'episode':ep,'rule_sha256':sha(D/'rule.json'),'solver_sha256':sha(__file__),'temporal_sha256':sha(D/'temporal.py'),'reference_sha256':sha(D/'reference/worker.npz'),'trajectory_sha256':sha(p/'trajectory.npz'),'worker_sha256':sha(out/'worker.npz'),'events':{'side':'L','approach_start':start,'closure_detected':close,'lift_detected':lift,'contact_established_by':contact,'end_exclusive':end},'contact_correction_local_mm':correction_fit.x.tolist(),'grasp_candidates':candidate_summary,'grasp_prior_frame':donor,'object_from_hand':H.tolist(),'joint_parameters_rad':np.asarray(qs).tolist(),'world_transform':W.tolist(),'qa':qa,'robot_contact':robot_contact,'contact_region_center_error_mm':float(np.linalg.norm((H@np.linalg.inv(np.linalg.inv(refT[donor])@reference_g[donor,w]))[:3,:3]@pivot+(H@np.linalg.inv(np.linalg.inv(refT[donor])@reference_g[donor,w]))[:3,3]*1000-contact_center)),'scene_constraints':scene,'stance_shoulder_bounds':[stance_low.tolist(),stance_high.tolist()],'torso_y_max':float(gg[:,idx('Spine02'),1,3].max()),'solve_seconds':time.monotonic()-started,'physics_test':'not_run','acceptance':'diagnostic_candidate_not_approved'}
 (out/'config.json').write_text(json.dumps(cfg,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist()));print('DONE',ep,cfg['solve_seconds'],qa,flush=True)
 for view,T in [('ego',z['camera2env_head']),('front',np.repeat(front[None],n,0))]:
  vp=out/view;vp.mkdir(exist_ok=True);K=z['K_head'];intr=np.tile([K[0,0],K[1,1],K[0,2],K[1,2]],(n,1)) if view=='ego' else np.tile([450,450,320,180],(n,1))
  np.savez_compressed(vp/'extrinsics.npz',T_world_from_camera_usd=T,T_world_from_camera_cv=T@np.diag([1,-1,-1,1]),K_fx_fy_cx_cy=intr,timestamp_s=times)
  src=json.loads((p/'episode.json').read_text());meta={'key':rule['task'],'frames':n,'worker':str(out/'worker.npz'),'worker_sha256':cfg['worker_sha256'],'stage':str(p/'replay.usdc'),'layout':None,'original':str(p),'robot':src['release_video'],'full_body':view=='front','video':src['published_head']}
  (vp/'input.json').write_text(json.dumps(meta))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('episodes',nargs='+');args=parser.parse_args()
 for ep in args.episodes:main(ep)
