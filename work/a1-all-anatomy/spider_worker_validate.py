"""Audit upstream physical results on the original native Worker skin.

No result from this script is a publication approval: the simulated floating
wrist must subsequently be reached by the whole arm, and both official ego
and fixed front views must be checked. It never edits source trajectories.
"""
from precision_motion import *
from free_load import physics
from native_hand_self import palm_hits


def inspect(scene_dir, run_name='mpc'):
    path=Path(scene_dir);meta=read(path/'export.json')
    c=PinchMotion(meta['task'],meta['event']);source=dict(np.load(meta['source_worker']))
    assert hashlib.sha256(Path(meta['source_worker']).read_bytes()).hexdigest()==meta['source_worker_sha256']
    scene=dict(np.load(path/'scene.npz'));result=dict(np.load(path/run_name/'trajectory_cpu.npz'))
    model=physics.mj.MjModel.from_xml_path(str(path/'scene.xml'))
    fr=result['frame'].astype(int)
    assert np.all(np.diff(fr)==1) and fr[0]==0, 'physical reference clock must be monotonic'
    frames=scene['source_frames'][fr];qpos=result['qpos'];x=source['local'][frames].astype(float).copy()
    for bone in c.ids.ravel():x[:,bone,:3,:3]=rest[bone,:3,:3]
    finger_q=[]
    for spec in meta['joint_specs']:
        j=model.joint(spec['name']);address=int(j.qposadr[0]);finger_q.append(address)
        x[:,spec['bone'],:3,:3]=x[:,spec['bone'],:3,:3]@axisrot(spec['axis'],qpos[:,address])
    W=source['world_transform'];g=fk(x,parents,W)
    wr=int(model.joint('wrist_rotation').qposadr[0])
    pos=np.array([int(model.joint('wrist_'+str(i)).qposadr[0]) for i in range(3)])
    g[:,c.w,:3,:3]=R.from_quat(qpos[:,wr:wr+4][:,[1,2,3,0]]).as_matrix()
    g[:,c.w,:3,3]=qpos[:,pos]
    if meta.get('native_skin_frame_version')==2:
        delta=g[:,c.w]@np.linalg.inv(scene['native_wrist_world_ref'][fr])
        for j,bone in enumerate(scene['native_skin_support_bones']):
            g[:,bone]=delta@scene['native_skin_support_world'][fr,j]
    for bone in c.ids.ravel():g[:,bone]=g[:,parents[bone]]@x[:,bone]
    verts=whole_skin(g,c.sk)
    # Query the original object SDF at the object's SIMULATED pose by mapping
    # query points into the reference instance. Do not score against a driven
    # body or modify object state to make the contact check pass.
    physical=result['object_pose'][:,0];Q=R.from_quat(physical[:,3:]).as_matrix()
    objlocal=np.einsum('nvi,nij->nvj',verts-physical[:,:3,None].transpose(0,2,1),Q)
    transformed=np.einsum('nvi,nji->nvj',objlocal,c.O[frames,:3,:3])+c.O[frames,None,:3,3]
    distance=c.field.query(transformed,frames)*1000
    cross=hits_all(g,c.sk)
    palm_cross=palm_hits(g,c.sk)
    angle=angles(x,rest,names,c.s)
    violations=[]
    maxes=np.stack([angular['MCP_max'],[85]*4,[65]*4],axis=1)
    for i,j in zip(*np.where(np.any((angle<-.08)|(angle>maxes+.08),axis=0))):
        violations.append([int(i),int(j)])
    thumb=deg(np.linalg.norm(matrot(tr(rest[c.ids[0],:3,:3])@x[:,c.ids[0],:3,:3]),axis=-1))
    thumb_bad=np.any(thumb>np.array([68,55,65])+.08,axis=1)
    from thumb_constraints import NativeThumb
    thumb_axes=NativeThumb(c)
    thumb_detail=thumb_axes.measure(tr(rest[c.ids[0],:3,:3])@x[:,c.ids[0],:3,:3])
    off_hinge=np.any(thumb_detail['off_hinge_deg']>.25,axis=1)
    tips=np.stack([abs(distance[:,p]).min(1) for p in c.pads],1)
    loaded=(frames>=c.a)&(frames<c.b)
    target=c.O[frames,:3,3]
    lift=float((physical[:,2].max()-physical[0,2])*1000)
    target_lift=float((target[:,2].max()-target[0,2])*1000)
    info=dict(status='not_accepted_requires_whole_arm_scene_and_visual_validation',
              native_skin_frame_version=meta.get('native_skin_frame_version',1),
              native_skin_frame_warning=None if meta.get('native_skin_frame_version')==2 else 'Legacy isolated wrist did not transport forearm-weighted palm. Palm and depth measurements are not reliable acceptance evidence.',
              frames=len(fr),full_physical_clip=len(fr)==len(scene['source_frames']),
              upstream_metrics=read(path/run_name/'metrics.json'),
              native_cross_source_frames=frames[cross>0].tolist(),
              native_palm_cross_source_frames=frames[palm_cross>0].tolist(),
              native_long_finger_limit_violations=violations,
              native_thumb_limit_source_frames=frames[thumb_bad].tolist(),
              native_thumb_off_hinge_source_frames=frames[off_hinge].tolist(),
              native_thumb_peak_axial_deg=abs(thumb_detail['axial_component_deg']).max(0).tolist(),
              native_hand_penetration_max_mm=float(max(0,-distance.min())),
              native_opposed_pad_contact_fraction=float(((tips[:,0]<3)&(tips[:,1]<3))[loaded].mean()) if loaded.any() else 0.,
              fingertip_contact_fraction=[float((tips[:,j]<3)[loaded].mean()) if loaded.any() else 0. for j in range(5)],
              finger_peak_joint_step_deg=max(peakrot(x[:,j,:3,:3]) for j in c.ids.ravel()),
              physical_rise_mm=lift,reference_rise_mm=target_lift,
              qpos_sha256=hashlib.sha256(qpos.tobytes()).hexdigest(),
              source_worker_sha256=meta['source_worker_sha256'])
    (path/run_name/'native-validation.json').write_text(json.dumps(info,indent=2))
    # Intermediate hand-only targets, explicitly NOT a playable full skeleton.
    np.savez_compressed(path/run_name/'native-hand-targets.npz',frames=frames,
                        finger_local=x[:,c.ids,:3,:3],wrist_world=g[:,c.w],
                        object_simulated=physical,source_worker_sha256=meta['source_worker_sha256'])
    print(json.dumps(info,indent=2))


if __name__=='__main__':inspect(*sys.argv[1:])
