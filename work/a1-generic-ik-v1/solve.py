"""Fixed-root native Worker retargeting using Mink, with object-local pad targets.

One rules file for the whole cross-episode development batch. No episode-specific overrides.
MuJoCo supplies kinematics/Jacobians and broad-phase collision limits only.
The source scene, object trajectory and camera arrays are never changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from geometry import Skin, field_data, fk, hits


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vector(x):
    return ' '.join(f'{v:.12g}' for v in np.asarray(x).ravel())


def quat(r):
    return vector(Rotation.from_matrix(r).as_quat()[[3,0,1,2]])


def ease(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 - 15*t + 6*t*t)


def body(parent, name, T):
    return ET.SubElement(parent, 'body', name=name, pos=vector(T[:3,3]), quat=quat(T[:3,:3]))


def rotation(axis, angle):
    return Rotation.from_rotvec(np.asarray(axis)*angle).as_matrix()


def build_model(rest, base, parents, names, world, pads, scene, rule):
    ix = names.index
    u,e,w = [ix('L_'+s) for s in ('Upperarm','Forearm','Hand')]
    g = fk(base[None], parents, world)[0]
    xml = ET.Element('mujoco', model='worker_native_left_arm')
    ET.SubElement(xml, 'compiler', angle='radian')
    defaults = ET.SubElement(xml, 'default')
    ET.SubElement(defaults, 'joint', damping='1', limited='true')
    ET.SubElement(defaults, 'geom', density='800', contype='1', conaffinity='1')
    wb = ET.SubElement(xml, 'worldbody')
    # Conservative chest capsule; native hand geometry is checked after solving.
    chest = g[ix('Spine02'),:3,3]
    ET.SubElement(wb, 'geom', name='torso', type='capsule',
                  fromto=vector(np.r_[chest+[0,0,-.24], chest+[0,0,-.02]]), size='.105')
    camera_body=ET.SubElement(wb,'body',name='camera_guard_body',mocap='true',pos=vector(scene['head_camera_position']))
    ET.SubElement(camera_body,'geom',name='camera_guard',type='sphere',size='.085')
    lo,hi = np.asarray(scene['support_bounds'])
    ET.SubElement(wb, 'geom', name='belt', type='box',
                  pos=vector((lo+hi)/2), size=vector((hi-lo)/2))
    clavicle=int(parents[u])
    p = body(wb, 'torso_frame', g[parents[clavicle]])
    p = body(p, 'clavicle', base[clavicle])
    ET.SubElement(p,'inertial',pos='0 0 0',mass='.01',diaginertia='.00001 .00001 .00001')
    ET.SubElement(p,'joint',name='clavicle_protraction',type='hinge',axis=vector(g[clavicle,:3,:3].T@np.array([0.,0.,1.])),range=vector(np.deg2rad(rule['clavicle_degrees'])))
    p = body(p, 'upper', rest[u])
    joint_names = ['clavicle_protraction']
    limits = [*rule['shoulder_degrees'], rule['elbow_degrees'], rule['forearm_degrees'], *rule['wrist_degrees']]

    def joint(parent, name, axis, i):
        ET.SubElement(parent,'joint',name=name,type='hinge',axis=vector(axis),range=vector(np.deg2rad(limits[i])))
        joint_names.append(name)

    for i,axis in enumerate(np.eye(3)):
        joint(p,'shoulder_'+str(i),axis,i)
    ET.SubElement(p,'geom',name='upper_arm',type='capsule',fromto=vector(np.r_[np.zeros(3),rest[e,:3,3]]),size='.034')
    p = body(p,'elbow',rest[e])
    ET.SubElement(p,'inertial',pos='0 0 0',mass='.01',diaginertia='.00001 .00001 .00001')
    joint(p,'elbow_flex',[1,0,0],3)
    p = body(p,'forearm',np.eye(4))
    axis = rest[w,:3,3] / np.linalg.norm(rest[w,:3,3])
    joint(p,'forearm_roll',axis,4)
    ET.SubElement(p,'geom',name='forearm_geom',type='capsule',fromto=vector(np.r_[np.zeros(3),rest[w,:3,3]]),size='.025')
    p = body(p,'hand',rest[w])
    joint(p,'wrist_flex',[0,0,1],5)
    joint(p,'wrist_dev',[1,0,0],6)
    ET.SubElement(p,'geom',name='wrist_geom',type='sphere',size='.025')
    ET.SubElement(p,'site',name='wrist',pos='0 0 0')
    for i,pt in enumerate(pads):
        ET.SubElement(p,'site',name='pad'+str(i),pos=vector(pt))
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    q0 = np.r_[0.,Rotation.from_matrix(rest[u,:3,:3].T@base[u,:3,:3]).as_euler('XYZ'),np.deg2rad([20,0,0,0])]
    q0 = np.clip(q0,model.jnt_range[:,0]+1e-5,model.jnt_range[:,1]-1e-5)
    return model,q0,xml,joint_names


def tasks_for(model, rule, q0):
    pads = [mink.FrameTask('pad'+str(i),'site',position_cost=rule['contact_cost'],orientation_cost=0.) for i in range(2)]
    wrist = mink.FrameTask('wrist','site',position_cost=rule['wrist_position_cost'],orientation_cost=rule['wrist_orientation_cost'])
    posture = mink.PostureTask(model,cost=rule['posture_cost'])
    posture.set_target(q0)
    return pads,wrist,posture


def set_targets(pad_tasks, wrist_task, target, pad_local):
    wrist_task.set_target(mink.SE3.from_matrix(target))
    for task,pad in zip(pad_tasks,pad_local):
        task.set_target(mink.SE3.from_translation(target[:3,:3]@pad+target[:3,3]))


def broad_limits(model, rule):
    collision=mink.CollisionAvoidanceLimit(
        model,geom_pairs=[(['forearm_geom','wrist_geom'],['torso','belt']),
                          (['upper_arm','forearm_geom','wrist_geom'],['camera_guard'])],
        minimum_distance_from_collisions=rule['minimum_clearance_m'],collision_detection_distance=.07)
    if len(collision.geom_id_pairs) != 7:
        raise RuntimeError('Expected seven active collision pairs; check geometry masks')
    return [mink.ConfigurationLimit(model),collision]


def native_pose(config, base, parents, names, world):
    x = base.copy()
    u,e,w = [names.index('L_'+s) for s in ('Upperarm','Forearm','Hand')]
    g = fk(x[None],parents,world)[0]
    for j,b in [(int(parents[u]),'clavicle'),(u,'upper'),(e,'forearm'),(w,'hand')]:
        T = config.get_transform_frame_to_world(b,'body').as_matrix()
        x[j,:3,:3] = g[parents[j],:3,:3].T@T[:3,:3]
        g = fk(x[None],parents,world)[0]
    # Rotation-only arm export must preserve the original rest bone lengths.
    expected=config.get_transform_frame_to_world('hand','body').translation()
    if np.linalg.norm(g[w,:3,3]-expected)>1e-6:
        raise RuntimeError('Native rig/MuJoCo FK mismatch')
    return x


def main(args):
    here=Path(__file__).resolve().parent
    rule=json.loads((here/'rule.json').read_text())
    for ep in rule['episodes']:
        solve_episode(args,ep,rule,here)


def solve_episode(args,ep,rule,here):
    started=time.monotonic()
    p=args.output/ep
    meta=json.loads((p/'prepared.json').read_text());source=Path(meta['source'])
    require_hashes={source/'trajectory.npz':meta['trajectory_sha256'],source/'replay.usdc':meta['stage_sha256'],p/'prepared.npz':meta['prepared_sha256']}
    for file,expected in require_hashes.items():
        if sha(file)!=expected:raise RuntimeError(f'Changed source {file}')
    if meta['rule_sha256']!=sha(here/'rule.json'):raise RuntimeError('Rule changed after preparation')
    z=np.load(source/'trajectory.npz');prepared=np.load(p/'prepared.npz');n=len(z['frame_index'])
    times=z['published_timestamp_s'];dt=float(np.median(np.diff(times)))
    rest,base,parents=prepared['rest'],prepared['base'],prepared['parents']
    names=[str(s).split('/')[-1] for s in prepared['names']];ix=names.index
    rig=dict(rest=rest,parents=parents,names=prepared['names'])
    sk=Skin(args.run/'a1-slender-grip/skin-L.npz',rig,'L')
    field=args.run/'a1-hoi-quality/pick_the_package_on_conveyor/objects/package_0/field.npz'
    _,sdf=field_data(field)
    objects=np.repeat(np.eye(4)[None],n,axis=0)
    objects[:,:3,:3]=Rotation.from_quat(z['package_0/orientation'][:,[1,2,3,0]]).as_matrix()
    objects[:,:3,3]=z['package_0/translation']
    gap=z['states.left_gripper.position'].ravel()
    edges=np.where(np.diff(np.r_[False,gap<rule['gripper_threshold_m'],False].astype(int)))[0].reshape(-1,2)
    if len(edges)!=1:raise RuntimeError('Unsupported contact sequence')
    close,end=map(int,edges[0]);contact=max(0,close-round(rule['contact_lead_seconds']/dt))
    start=max(0,contact-round(rule['approach_seconds']/dt))
    fingers=[ix('L_'+d+str(j)) for d in ('Thumb','Index','Mid','Ring','Pinky') for j in (1,2,3)]
    world=prepared['world'].copy();world[:3,:3]=np.diag([-1.,-1.,1.])
    g0=fk(base[None],parents,world)[0];scene=dict(meta['scene']);robot=np.asarray(scene['robot_position'])
    scene['head_camera_position']=z['camera2env_head'][0,:3,3].tolist()
    target_y=min(robot[1]+.08,scene['near_edge_y']-.16)
    best=None;trials=[]
    sample=np.unique(np.linspace(contact,end-1,9).astype(int))
    for ci,(H,grip) in enumerate(zip(prepared['H'],prepared['grip'])):
        # Exact native pad offsets of this grasp; only the arm moves in Mink.
        shape=base.copy();shape[fingers,:3,:3]=grip
        gg=fk(shape[None],parents,world)[0]
        verts=(sk.points(gg)-gg[ix('L_Hand'),:3,3]*1000)@gg[ix('L_Hand'),:3,:3]*.001
        material=verts@H[:3,:3].T+H[:3,3]
        distance=sdf(material*1000)
        pads=np.stack([verts[t[np.argsort(abs(distance[t]))[:5]]].mean(0) for t in sk.tip[:2]])
        target=objects@H
        for height, advance, lateral in [(h, a, x) for h in (.24,.34,.44) for a in (.12,.18) for x in (0.,.08,.16)]:
            target_y=min(robot[1]+advance,scene['near_edge_y']-.135)
            W=world.copy()
            W[:3,3]+=np.array([robot[0]+lateral,target_y,scene['support_z']+height]) - np.array([*g0[ix('Spine02'),:2,3],g0[ix('L_Upperarm'),2,3]])
            model,q0,xml,joints=build_model(rest,base,parents,names,W,pads,scene,rule)
            cfg=mink.Configuration(model,q=q0)
            pt,wt,post=tasks_for(model,rule,q0);tasks=[*pt,wt,post]
            limits=broad_limits(model,rule)+[mink.VelocityLimit(model,{j:np.deg2rad(rule['joint_velocity_degrees_s']) for j in joints})]
            worst=0.;elbow_pen=0.;rotation_error=0.;minimum_bend=10.;seedq=None;key_q=[]
            try:
                for f in sample:
                    cfg.data.mocap_pos[0]=z['camera2env_head'][f,:3,3]
                    mujoco.mj_forward(model,cfg.data)
                    set_targets(pt,wt,target[f],pads)
                    for _ in range(150):
                        v=mink.solve_ik(cfg,tasks,.02,rule['qp_solver'],limits=limits,damping=1e-5)
                        cfg.integrate_inplace(v,.02)
                    if seedq is None:seedq=cfg.q.copy()
                    key_q.append(cfg.q.copy())
                    for task,pad in zip(pt,pads):
                        actual=cfg.get_transform_frame_to_world(task.frame_name,'site').translation()
                        worst=max(worst,float(np.linalg.norm(actual-(target[f,:3,:3]@pad+target[f,:3,3]))))
                    actual_hand=cfg.get_transform_frame_to_world('hand','body').as_matrix()
                    rotation_error=max(rotation_error,float(Rotation.from_matrix(target[f,:3,:3].T@actual_hand[:3,:3]).magnitude()))
                    minimum_bend=min(minimum_bend,float(cfg.q[4]))
                    shoulder=cfg.get_transform_frame_to_world('upper','body').translation()
                    elbow=cfg.get_transform_frame_to_world('forearm','body').translation()
                    elbow_pen=max(elbow_pen,float(max(0,elbow[0]-shoulder[0]-.03)))
                score=worst+rotation_error*.05+elbow_pen*.1+max(0,.45-minimum_bend)*.02+.001*abs(height-.34)+.001*advance+.001*abs(lateral)
                trials.append(dict(candidate=ci,height=height,advance=advance,lateral=lateral,pad_error_mm=worst*1000,rotation_error_deg=rotation_error*180/np.pi,minimum_bend_deg=minimum_bend*180/np.pi,elbow_inward_m=elbow_pen))
                if best is None or score<best[0]:best=(score,ci,W,H,grip,pads,q0,seedq,xml,joints,np.array(key_q))
            except Exception as exc:
                trials.append(dict(candidate=ci,height=height,advance=advance,lateral=lateral,error=str(exc)))
        print(ep,'candidate',ci,'stance trials',trials[-3:],flush=True)
    if best is None:raise RuntimeError('No feasible IK stance')
    _,ci,W,H,grip,pads,q0,seedq,xml,joints,key_q=best
    guide=np.stack([np.interp(np.arange(n),sample,key_q[:,j]) for j in range(model.nq)],axis=1)
    model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    cfg=mink.Configuration(model,q=q0)
    pt,wt,post=tasks_for(model,rule,q0);tasks=[*pt,wt,post]
    limits=broad_limits(model,rule)+[mink.VelocityLimit(model,{j:np.deg2rad(rule['joint_velocity_degrees_s']) for j in joints})]
    frame_limit=mink.ConfigurationLimit(model)
    limits.append(frame_limit)
    idle=cfg.get_transform_frame_to_world('hand','body').as_matrix()
    target=objects@H
    # One common lift-then-reach waypoint; solve backward from the contact branch.
    clear=target[contact].copy()
    clear[:3,3]=[target[contact,0,3],scene['near_edge_y']-.10,scene['support_z']+.20]
    cfg.update(seedq)
    cfg.data.mocap_pos[0]=z['camera2env_head'][contact,:3,3]
    mujoco.mj_forward(model,cfg.data)
    set_targets(pt,wt,clear,pads)
    post.set_target(seedq)
    for _ in range(180):
        v=mink.solve_ik(cfg,tasks,.02,rule['qp_solver'],limits=limits[:-1],damping=1e-5)
        cfg.integrate_inplace(v,.02)
    clearq=cfg.q.copy()
    cfg.update(q0)
    sequence=[];qs=[];errors=[]
    for f in range(n):
        cfg.data.mocap_pos[0]=z['camera2env_head'][f,:3,3]
        mujoco.mj_forward(model,cfg.data)
        desired=target[f].copy()
        posture_target=guide[f]
        if f < contact:
            phase=np.clip((f-start)/max(1,contact-start),0,1)
            if phase < .55:
                alpha=ease(phase/.55)
                A,B=idle,clear
                posture_target=q0+(clearq-q0)*alpha
            else:
                alpha=ease((phase-.55)/.45)
                A,B=clear,target[f]
                posture_target=clearq+(seedq-clearq)*alpha
            desired[:3,3]=(1-alpha)*A[:3,3]+alpha*B[:3,3]
            desired[:3,:3]=A[:3,:3]@Rotation.from_rotvec(
                Rotation.from_matrix(A[:3,:3].T@B[:3,:3]).as_rotvec()*alpha).as_matrix()
        if f >= start:
            set_targets(pt,wt,desired,pads)
            # Every phase uses the same collision and source-frame velocity constraints.
            previous=cfg.q.copy()
            step_bound=np.deg2rad(rule['joint_velocity_degrees_s'])*dt
            frame_limit.lower=np.maximum(model.jnt_range[:,0],previous-step_bound)
            frame_limit.upper=np.minimum(model.jnt_range[:,1],previous+step_bound)
            post.set_target(posture_target)
            for _ in range(rule['iterations_per_frame']):
                step=.02
                v=mink.solve_ik(cfg,tasks,step,rule['qp_solver'],limits=limits,damping=1e-5)
                cfg.integrate_inplace(v,step)
        x=native_pose(cfg,base,parents,names,W)
        closing=ease((f-(contact-round(.6/dt)))/max(1,round(.6/dt)))
        for j,jid in enumerate(fingers):
            a=prepared['open_hand'][jid,:3,:3];b=grip[j]
            x[jid,:3,:3]=a@Rotation.from_rotvec(Rotation.from_matrix(a.T@b).as_rotvec()*closing).as_matrix()
        axis=rest[ix('L_Hand'),:3,3];axis=axis/np.linalg.norm(axis)
        for suffix,fraction in [('ForearmTwist01',0.),('ForearmTwist02',.5)]:
            j=ix('L_'+suffix);x[j,:3,:3]=rest[j,:3,:3]@rotation(axis,float(cfg.q[5])*fraction)
        sequence.append(x);qs.append(cfg.q.copy())
        errors.append(max(np.linalg.norm(cfg.get_transform_frame_to_world('pad'+str(i),'site').translation()-(target[f,:3,:3]@pad+target[f,:3,3])) for i,pad in enumerate(pads)))
    sequence=np.asarray(sequence);qs=np.asarray(qs);g=fk(sequence,parents,W)
    depth=[];gaps=[];cross=[]
    for f in range(contact,end):
        vertices=sk.points(g[f]);local=(vertices-objects[f,:3,3]*1000)@objects[f,:3,:3]
        ds=sdf(local);depth.append(max(0,-float(ds.min())))
        gaps.append([float(np.sort(abs(ds[t]))[:5].mean()) for t in sk.tip[:2]])
    for f in np.unique(np.r_[np.linspace(max(0,contact-round(.6/dt)),contact,20).astype(int),end-1]):
        vertices=sk.points(g[f]);cross.append(sum(hits(vertices[a],vertices[b]) for i,a in enumerate(sk.faces) for b in sk.faces[i+1:]))
    wrist=g[:,ix('L_Hand'),:3,3];elbow=g[:,ix('L_Forearm'),:3,3]
    qa=dict(pad_target_error_max_mm=float(np.max(errors[contact:end])*1000),
            hand_object_penetration_max_mm=max(depth),tip_surface_gap_p95_mm=np.percentile(gaps,95,axis=0).tolist(),
            sampled_crossings=max(cross),wrist_step_max_mm=float(np.linalg.norm(np.diff(wrist,axis=0),axis=1).max()*1000),
            elbow_step_max_mm=float(np.linalg.norm(np.diff(elbow,axis=0),axis=1).max()*1000),
            wrist_acceleration_max_mm_frame2=float(np.linalg.norm(np.diff(wrist,n=2,axis=0),axis=1).max()*1000),
            body_translation_range_m=[0.,0.,0.],actual_joint_speed_peak_deg_s=float(np.max(abs(np.diff(qs,axis=0)))/dt*180/np.pi),joint_limits_satisfied=bool(np.all(qs>=model.jnt_range[:,0]-1e-6) and np.all(qs<=model.jnt_range[:,1]+1e-6)))
    q=rule['qa']
    qa['passed_geometry_subset']=qa['pad_target_error_max_mm']<=q['pad_error_mm'] and qa['hand_object_penetration_max_mm']<=q['penetration_mm'] and qa['sampled_crossings']==0 and qa['joint_limits_satisfied'] and qa['wrist_step_max_mm']<=q['wrist_step_mm'] and qa['elbow_step_max_mm']<=q['elbow_step_mm'] and qa['wrist_acceleration_max_mm_frame2']<=q['wrist_acceleration_mm_frame2']
    # Front camera has zero roll and faces the same upright body/table axis.
    center=(np.median(objects[:,:3,3],axis=0)+g[0,ix('Spine02'),:3,3])/2
    origin=center+[0,1.8,.65];zz=(origin-center)/np.linalg.norm(origin-center);xx=np.cross([0,0,1],zz);xx/=np.linalg.norm(xx)
    front=np.eye(4);front[:3,:3]=np.stack([xx,np.cross(zz,xx),zz],1);front[:3,3]=origin
    out=p/'human';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'worker.npz',local=sequence.astype('float32'),world_transform=W,source_frame=z['frame_index'],time=times,ego=z['camera2env_head'][0],front=front)
    ET.ElementTree(xml).write(out/'ik-model.xml',encoding='unicode')
    src=json.loads((source/'episode.json').read_text())
    K=np.diag([640/src['raw_head']['width'],360/src['raw_head']['height'],1.])@z['K_head']
    for view,T,intr in [('ego',z['camera2env_head'],[K[0,0],K[1,1],K[0,2],K[1,2]]),('front',np.repeat(front[None],n,0),[450,450,320,180])]:
        d=out/view;d.mkdir(exist_ok=True)
        np.savez_compressed(d/'extrinsics.npz',T_world_from_camera_usd=T,T_world_from_camera_cv=T@np.diag([1,-1,-1,1]),K_fx_fy_cx_cy=np.tile(intr,(n,1)),timestamp_s=times)
        info={'key':rule['task'],'frames':n,'worker':str(out/'worker.npz'),'worker_sha256':sha(out/'worker.npz'),'stage':str(source/'replay.usdc'),'layout':None,'original':str(source),'robot':src['release_video'],'full_body':view=='front','video':src['published_head']}
        (d/'input.json').write_text(json.dumps(info))
    config=dict(episode=ep,rule_sha256=sha(here/'rule.json'),solver_sha256=sha(__file__),trajectory_sha256=meta['trajectory_sha256'],stage_sha256=meta['stage_sha256'],worker_sha256=sha(out/'worker.npz'),
                backend='Mink 1.4.0 / DAQP; kinematics only',candidate_index=int(ci),stance_trials=trials,world_transform=W.tolist(),object_from_hand=H.tolist(),pad_local=pads.tolist(),
                events={'approach_start':start,'contact_established_by':contact,'closure_detected':close,'end_exclusive':end},qa=qa,solve_seconds=time.monotonic()-started,
                acceptance='private_candidate_not_human_approved',scene_collision='capsule proxy only; native surface visual audit pending')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    np.savez_compressed(out/'ik-parameters.npz',q=qs,timestamp_s=times)
    for file,expected in require_hashes.items():
        if sha(file)!=expected:raise RuntimeError('Source mutated during solve')
    print('DONE',ep,config['solve_seconds'],json.dumps(qa),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
