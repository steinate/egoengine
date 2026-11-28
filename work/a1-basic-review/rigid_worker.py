"""Compose the GenManip production scene and retarget each demonstrated grasp to Worker."""
from pathlib import Path
import sys,json,io,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize,least_squares
from scipy.ndimage import gaussian_filter1d
from pxr import Usd,UsdGeom,UsdUtils,UsdPhysics,Sdf,Gf
base=Path(__file__).resolve().parent; run=base.parent
sys.path[:0]=[str(run/'a1-worker-contact'),str(run/'task-pairs'),str(run/'human41')]
from human_control import Human
from camera_frame import eye_camera,pose_head
from worker_pads import Arm,IDLE,CLOSED,tip_local,rot,fingers
from reach import realize
exec((run/'a1-contact-expansion/extract_pair.py').read_text().split('import argparse')[0])
task=sys.argv[1];src=base/'matched_rigid'/task;dst=base/task;dst.mkdir(exist_ok=True)
report=json.loads((src/'source.json').read_text());layout=json.loads((src/'scene.json').read_text())
if report.get('legacy_stage'):
    data=np.load(src/'trajectory.npz');n=report['frames']
    scene=Usd.Stage.CreateNew(str(dst/'set.usda'))
    world=UsdGeom.Xform.Define(scene,'/World');scene.SetDefaultPrim(world.GetPrim())
    world.GetPrim().GetReferences().AddReference(report['legacy_stage'],'/World')
    scene.GetPrimAtPath('/World/Robot').SetActive(False)
    UsdGeom.SetStageMetersPerUnit(scene,1.)
    UsdGeom.SetStageUpAxis(scene,UsdGeom.Tokens.z)
    # The source trajectories already contain physics. Keep the render overlay visual-only.
    for prim in scene.Traverse():
        schemas=prim.GetMetadata('apiSchemas')
        if schemas:
            names=schemas.ApplyOperations([])
            if any(k.startswith(('Physx','Physics')) for k in names):
                prim.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit(
                    [k for k in names if not k.startswith(('Physx','Physics'))]))
    tracks={};entry=layout['paths']
    for key,path in entry.items():
        p=UsdGeom.Xformable(scene.GetPrimAtPath(path))
        mats=np.array([np.array(p.ComputeLocalToWorldTransform(i)).T for i in range(n)])
        p.ClearXformOpOrder();p.AddTransformOp(opSuffix='episode').Set(Gf.Matrix4d(mats[0].T.tolist()))
        tracks[key]=mats
    scene.GetRootLayer().Save();np.savez_compressed(dst/'objects.npz',**tracks)
    cams={s:data['camera2env_hand_'+k] for s,k in [('L','left'),('R','right')]}
else:
    dep=json.loads((src/'fetch.json').read_text())
    if dep['unresolved']:raise ValueError(dep['unresolved'])
    data=np.load(src/'trajectory.npz');n=report['frames']; names=[k.split('/')[-2] for k in report['objects']]
    old=Sdf.Layer.FindOrOpen(dep['scene']);patch=Sdf.Layer.CreateNew(str(dst/'base.usdc')) if not (dst/'base.usdc').exists() else Sdf.Layer.FindOrOpen(str(dst/'base.usdc'))
    patch.TransferContent(old)
    refs={**dep['resolved'],**dep['downloaded']}
    for k in old.GetExternalReferences():patch.UpdateExternalReference(k,refs[k])
    patch.Save()
    scene=Usd.Stage.CreateNew(str(dst/'set.usda')) if not (dst/'set.usda').exists() else Usd.Stage.Open(str(dst/'set.usda'))
    world=UsdGeom.Xform.Define(scene,'/World');scene.SetDefaultPrim(world.GetPrim())
    scene.SetTimeCodesPerSecond(30);UsdGeom.SetStageMetersPerUnit(scene,1.);UsdGeom.SetStageUpAxis(scene,UsdGeom.Tokens.z)
    root=UsdGeom.Xform.Define(scene,'/World/Set');root.GetPrim().GetReferences().SetReferences([Sdf.Reference(str(patch.realPath),Sdf.Path('/World'))])
    for x in list(root.GetPrim().GetChildren()):
        if any(s in x.GetName().lower() for s in ['franka','robot','panda','lift2','aloha']):x.SetActive(False)
    entry={};tracks={}
    for name in names:
        a=layout['layout'][name];path='/World/Set/'+a['prim_path'].split('/')[-1]
        if a.get('path'):
            asset=layout['resolved'].get(name) or dep['downloaded'][name]
            p=UsdGeom.Xform.Define(scene,path).GetPrim();p.GetReferences().SetReferences([Sdf.Reference(asset)])
        else:p=scene.GetPrimAtPath(path)
        if not p:raise ValueError(('missing prim',name,path))
        positions=data['observation/obj_pose/'+name+'/position'];qs=data['observation/obj_pose/'+name+'/orientation'];scale=data['observation/obj_pose/'+name+'/scale']
        mats=np.repeat(np.eye(4)[None],n,axis=0)
        mats[:,:3,:3]=Rotation.from_quat(qs[:,[1,2,3,0]]).as_matrix()*scale[:,None,:];mats[:,:3,3]=positions
        form=UsdGeom.Xformable(p);form.ClearXformOpOrder();attr=form.AddTransformOp(opSuffix='episode');attr.Set(Gf.Matrix4d(mats[0].T.tolist()))
        tracks[name]=mats;entry[name]=path
    # Explicit kinematic replay so hydra displays exactly the sampled transforms.
    for p in list(scene.Traverse()):
        if p.IsA(UsdPhysics.Joint) or p.IsA(UsdPhysics.Scene):p.SetActive(False)
        elif p.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
    scene.GetRootLayer().Save()
    np.savez_compressed(dst/'objects.npz',**tracks)
    with lmdb.open(str(Path(report['raw'])/'lmdb'),readonly=True,lock=False) as env,env.begin() as tx:
        cams={s:np.array(Safe(io.BytesIO(tx.get(('observation/'+k+'_camera/camera2env_pose').encode()))).load()) for s,k in [('L','left'),('R','right')]}
def samples(name):
    out=[];p=scene.GetPrimAtPath(entry[name]);root=np.linalg.inv(tracks[name][0])
    for c in Usd.PrimRange(p):
        if not c.IsA(UsdGeom.Mesh) or 'colli' in str(c.GetPath()).lower() or 'coacd' in str(c.GetPath()).lower():continue
        m=UsdGeom.Mesh(c);pts=m.GetPointsAttr().Get(0)
        if not pts:continue
        v=np.array(pts);M=root@np.array(UsdGeom.Xformable(c).ComputeLocalToWorldTransform(0)).T
        out.append(v@M[:3,:3].T+M[:3,3])
    if not out:raise ValueError(('missing target geometry',name))
    return np.concatenate(out)
def normalized(v):return v/max(np.linalg.norm(v),1.e-9)
canonical=np.eye(3) if report.get('legacy_stage') else rot(2,np.pi/2)
h=Human();body=pose_head(h,h.rest,25);g=h.fk(body);targets={};values={};contacts={};records=[]
for side,sideword in [('L','left'),('R','right')]:
    C=cams[side];tip_offset=np.array([-.04,0,-.105]);tcp=C[:,:3,3]+C[:,:3,:3]@tip_offset
    f=np.zeros(n);active=np.zeros(n,dtype=bool);target=tcp.copy()
    handle_rotation=None
    for i,goal in enumerate(layout['task_path']):
        arm_name=goal['arm']
        if arm_name=='auto':
            window=slice(layout['frame_status'][f'{i}/post_grasp'],layout['frame_status'][f'{i}/pre_place'])
            travel={k:np.abs(np.diff(data[f'states.{k}_joint.position'][window],axis=0)).sum() for k in ['left','right']}
            if max(travel.values())<2*max(min(travel.values()),.001):raise ValueError(('ambiguous arm',i,travel))
            arm_name=max(travel,key=travel.get)
        if arm_name!=sideword:continue
        name=goal['obj1_uid'];M=tracks[name];timing=layout['frame_status']
        start=timing[f'{i}/grasp'];end=timing[f'{i}/post_place'];j=timing[f'{i}/post_grasp']
        moved=np.linalg.norm(M[start:end,:3,3]-M[start,:3,3],axis=1)
        first=np.where(moved>.002)[0];onset=start+int(first[0]) if len(first) else j
        # Calibrate the source hand offset on lift rather than at the open pre-grasp pose.
        j=min(max(j,onset),end-1);cloud=samples(name);w=cloud@M[j,:3,:3].T+M[j,:3,3]
        contact=w[np.linalg.norm(w-tcp[j],axis=1).argmin()];local=np.linalg.solve(M[j,:3,:3],contact-M[j,:3,3])
        anchored=M[:,:3,:3]@local+M[:,:3,3];begin=max(start,onset-5)
        last=np.flatnonzero(np.linalg.norm(np.diff(M[:,:3,3],axis=0),axis=1)[begin:end]>.0008)
        release=min(end,begin+int(last[-1])+3) if len(last) else end
        gap=data['states.'+sideword+'_gripper.position'].reshape(-1)
        shut=float(np.median(gap[j:min(end,j+12)]))
        reopen=np.where(gap[j:end]>shut+max(.002,(np.quantile(gap,.95)-shut)*.35))[0]
        if len(reopen):release=min(release,j+int(reopen[0]))
        if name=='watering_can' and arm_name=='right':
            release=j+int(reopen[0]) if len(reopen) else end
            handle_rotation=M[:,:3,:3]@np.linalg.inv(M[j,:3,:3])
        release=max(release,begin+6)
        blend=np.clip(np.minimum((np.arange(n)-begin+18)/18,(release+15-np.arange(n))/15),0,1)
        blend=blend**2*(3-2*blend);target=(1-blend[:,None])*target+blend[:,None]*anchored
        f=np.maximum(f,blend);active[begin:release]=True
        records.append(dict(side=side,object=name,begin=int(begin),end=int(release),source_onset=int(onset),local_contact=local.tolist()))
    sign=1 if side=='R' else -1
    orient=rot(2,-sign*.23)@rot(0,-.40)@np.array([[0,0,-sign],[0,1,0],[sign,0,0.]])
    flex=IDLE+(CLOSED-IDLE)*f[:,None]
    lookup={x:tip_local(h,side,IDLE+(CLOSED-IDLE)*x)[:3].mean(0) for x in np.unique(f.round(3))}
    off=np.array([lookup[x] for x in f.round(3)])
    t=np.repeat(np.eye(4)[None],n,axis=0);t[:,:3,:3]=orient;t[:,:3,3]=target@canonical.T-off@orient.T
    if handle_rotation is not None:
        # Approach the handle from beside the can and rotate with it during the pour.
        palm=rot(1,.98)@orient
        t[:,:3,:3]=handle_rotation@palm
        t[:,:3,3]=target-np.einsum('nij,nj->ni',t[:,:3,:3],off)
    targets[side]=t;contacts[side]=active;values[side]=flex
if task=='watering_plants_right_arm':
    # Stand along the near side of the table. The can travels across the body and up to eye height.
    canonical=rot(2,-np.pi/2)
    for target_frames in targets.values():
        target_frames[:,:3,:]=canonical@target_frames[:,:3,:]
used={s:t[contacts[s]][::2,:3,3] for s,t in targets.items() if contacts[s].any()}
pts=np.concatenate(list(used.values()));eye0=eye_camera(h,body,45)[:3,3]
aim=np.median(pts,axis=0);neutral=aim+np.array([0,-.34,.40])-eye0
shoulder={s:g[h.idx(s+'_Upperarm'),:3,3] for s in used}
def loss(shift):
    excess=np.concatenate([np.maximum(np.linalg.norm(p-shoulder[s]-shift,axis=1)-.47,0) for s,p in used.items()])
    eye_clearance=0.
    if task=='watering_plants_right_arm':
        # Keep the wrist in front of the face during the high part of the recorded lift.
        high=pts[pts[:,2]>np.quantile(pts[:,2],.65)]
        eye_clearance=20*max(0,.34-np.min(np.linalg.norm(high-eye0-shift,axis=1)))**2
    return 3200*max(excess)**2+200*np.mean(excess**2)+np.linalg.norm(shift-neutral)**2+eye_clearance
h.world[:3,3]=minimize(loss,neutral,method='Powell').x
anim=np.repeat(body[None],n,axis=0);errors={}
for side,t in targets.items():
    sign=1 if side=='R' else -1;arm=Arm(h,side,body,28);arm.pad_offsets=tip_local(h,side,CLOSED)[:2]
    idle=h.fk(body)[h.idx(side+'_Upperarm'),:3,3]+[sign*.035,.15,-.35]
    # Smoothly return a resting hand to the body when the official task uses the other arm.
    active=contacts[side];weight=np.zeros(n)
    if active.any():
        from scipy.ndimage import distance_transform_edt
        weight=np.clip(1-distance_transform_edt(~active)/70,0,1);weight=weight**2*(3-2*weight)
    t[:,:3,3]=weight[:,None]*t[:,:3,3]+(1-weight[:,None])*idle
    k=int(np.where(active)[0][len(np.where(active)[0])//2]) if active.any() else 0
    ref,_=arm.solve(t[k]);err=[]
    for i in range(n):
        p=realize(h,arm,ref,anim[i],t[i]);anim[i]=fingers(h,side,values[side][i],p)
        if active[i]:err.append(np.linalg.norm(h.fk(p)[h.idx(side+'_Hand'),:3,3]-t[i,:3,3]))
    if err:errors[side]=[float(np.median(err)),float(np.max(err))]
eye=eye_camera(h,body,45);work=np.concatenate([(tracks[r['object']][r['begin']:r['end'],:3,:3]@r['local_contact']+tracks[r['object']][r['begin']:r['end'],:3,3])@canonical.T for r in records])
a=work.min(0);b=work.max(0);aim=(a+b)*.5
forward=normalized(aim-eye[:3,3]);right=normalized(np.cross(forward,[0,0,1]));eye[:3,:3]=np.stack([right,np.cross(right,forward),-forward],axis=1)
coords=(work-eye[:3,3])@eye[:3,:3];lens=float(np.clip(np.min(np.array([16.5,9.])/np.max((abs(coords[:,:2])+.09)/(-coords[:,2:]),axis=0)),6.,18.))
eye[:3,:]=canonical.T@eye[:3,:];W=h.world.copy();W[:3,:]=canonical.T@W[:3,:]
np.savez_compressed(dst/'worker.npz',local=anim.astype('f4'),world_transform=W,ego=eye,time=data['timestamp'],source_frame=data['frame_index'])
parquet=Path(report['parquet']);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report.update(kind='rigid',paths=entry,contacts=records,fixed_eye=True,reach_error_m=errors,ego_focal_mm=lens,worker_sha256=sha(dst/'worker.npz'),trajectory_sha256=sha(src/'trajectory.npz'),asset=str(dst/'set.usda'),robot=str(parquet.parents[2]/'videos'/parquet.parent.name/'images.rgb.head'/parquet.with_suffix('.mp4').name))
if 'production_robot' in report:report['robot']=report['production_robot']
(dst/'retarget.json').write_text(json.dumps(report,indent=2));print(task,errors,flush=True)
