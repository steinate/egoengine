"""Export native Worker articulation to the upstream SPIDER CPU scene contract.

The free object's recorded path is a reward reference, never a controller.
This export is an isolated rigid-object acquisition test, not whole-scene
validation. Native skinned surfaces remain the final acceptance geometry.
"""
from precision_motion import *
from free_load import old_archive, physics, ConvexHull
from candidate_event import resolve_event
import xml.etree.ElementTree as ET


def vec(x):
    return ' '.join(f'{v:.12g}' for v in np.asarray(x).ravel())


def quat(matrix):
    return R.from_matrix(matrix).as_quat()[..., [3, 0, 1, 2]]


def export(key, candidate, label='native-cpu', reference_grip=None):
    event=resolve_event(key,reference_grip or candidate)
    if reference_grip and resolve_event(key,candidate)!=event:
        raise ValueError('Whole-arm candidate and reference grip select different events')
    c = PinchMotion(key, event)
    source = dest/'affordance-review'/key/candidate
    worker = dict(np.load(source))
    x = worker['local'].astype(float).copy()
    grip_path=None
    if reference_grip:
        grip_path=dest/'affordance-review'/key/reference_grip
        grip=dict(np.load(grip_path))
        assert not grip['cross'] and not len(grip['open_cross_frames'])
        assert not grip.get('palm_cross',0) and not len(grip.get('open_palm_cross_frames',[]))
        close=ease((np.arange(len(x))-c.a+24)/24)
        x[:,c.ids,:3,:3]=qslerp(np.broadcast_to(grip['open_shape'],(len(x),*grip['shape'].shape)),grip['shape'],close[:,None,None,None])
        if hasattr(c,'thumb_model'):
            from native_hand_motion import interpolate_shapes
            x[:,c.ids,:3,:3]=interpolate_shapes(rest[c.ids,:3,:3],grip['open_shape'],grip['shape'],close,c.s)
    G = fk(x, parents, worker['world_transform'])
    support_bones=np.array([int(b) for b in c.sk.bones
                           if int(b)!=c.w and int(b) not in c.ids.ravel()],dtype=int)
    if reference_grip:
        # Test the grasp proposal independently BEFORE whole-arm IK. This is
        # explicitly a floating-hand reference, not a playable human skeleton.
        closed=c.O@grip['M'];opened=c.O@grip['open_M']
        G[:,c.w,:3,:3]=sequence_slerp(opened[:,:3,:3],closed[:,:3,:3],close[:,None])
        G[:,c.w,:3,3]=opened[:,:3,3]*(1-close[:,None])+closed[:,:3,3]*close[:,None]
        # The native palm includes forearm-twist skin weights. A floating hand
        # must carry those influences in its own frame, not leave them at the
        # unrelated whole-arm candidate's pose. The static grasp fitter uses
        # the rest wrist/support relationship; preserve precisely that here.
        rest_global=fk(rest[None],parents,np.eye(4))[0]
        for bone in support_bones:
            G[:,bone]=G[:,c.w]@np.linalg.inv(rest_global[c.w])@rest_global[bone]
        for bone in c.ids.ravel():G[:,bone]=G[:,parents[bone]]@x[:,bone]
    start = max(0, c.a-35)
    peak = c.a + np.argmax(c.O[c.a:c.b, 2, 3])
    end = min(c.b, int(peak)+25)
    frames = np.arange(start, end)
    out = dest/'affordance-review'/key/label
    out.mkdir(parents=True, exist_ok=True)
    probe=None
    for candidate_probe in sorted(old_archive.glob('airborne/*/'+key+'/'+str(event)+'/probe.npz')):
        receipt=read(candidate_probe.with_name('meta.json'))
        lo,hi=receipt['frames']
        if receipt['object']!=c.ev['object'] or not 0<=lo<hi<=len(c.O):continue
        with np.load(candidate_probe) as archive:
            if archive['T'].shape!=c.O[lo:hi].shape or not np.allclose(archive['T'],c.O[lo:hi],atol=.0002,rtol=0):continue
        probe=candidate_probe;break
    if probe is None:
        raise FileNotFoundError('No archived collision geometry matches this event, object and episode trajectory')
    with np.load(probe) as archive:
        pieces = {k: archive[k] for k in archive if k.startswith('obj_')}
    entry = read(old_archive/'asset_mass'/(key+'.json'))['values'][c.ev['object']]
    assert len(entry['bodies']) == 1
    mass = float(entry['bodies'][0]['mass_kg'])
    finger_kp=float(os.getenv('A1_FINGER_SERVO_KP','1.5'))
    finger_kv=.03*np.sqrt(finger_kp/1.5)
    T = c.O[frames]
    vertices = np.concatenate(list(pieces.values()))
    table = float((vertices@T[0, :3, :3].T+T[0, :3, 3])[:, 2].min())

    root = ET.Element('mujoco', model='native_worker_isolated_grasp')
    ET.SubElement(root, 'compiler', angle='radian', autolimits='true')
    ET.SubElement(root, 'option', timestep=str(1/600), gravity='0 0 -9.81',
                  integrator='implicitfast', cone='elliptic', iterations='40')
    default = ET.SubElement(root, 'default')
    ET.SubElement(default, 'geom', friction='.65 .0015 .0001', condim='4',
                  solref='.006 1', solimp='.95 .99 .001', margin='0')
    asset = ET.SubElement(root, 'asset')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', name='table', type='plane', pos=vec([0,0,table]),
                  size='2 2 .01', condim='3')
    actuators = ET.SubElement(root, 'actuator')
    palm = ET.SubElement(world, 'body', name=names[c.w], gravcomp='1')
    for i, axis in enumerate(np.eye(3)):
        name = 'wrist_'+str(i)
        ET.SubElement(palm, 'joint', name=name, type='slide', axis=vec(axis),
                      armature='.01', damping='2')
        ET.SubElement(actuators, 'position', name=name+'_position', joint=name,
                      kp='1000', forcerange='-30 30')
        ET.SubElement(actuators, 'velocity', joint=name, kv='30', forcerange='-30 30')
    ET.SubElement(palm, 'joint', name='wrist_rotation', type='ball',
                  damping='.1', armature='.0001')
    bodies = {c.w: palm}
    joint_values = {}
    joint_bounds = {}
    joint_specs = []
    torque_profile=os.getenv('A1_FINGER_TORQUE_PROFILE','legacy')
    for d, digit in enumerate(c.ids):
        for segment, bone in enumerate(digit):
            bone = int(bone)
            parent = int(parents[bone])
            assert parent in bodies, names[bone]
            rel = tr(rest[bone, :3, :3])@x[frames, bone, :3, :3]
            body = ET.SubElement(bodies[parent], 'body', name=names[bone],
                                 pos=vec(rest[bone, :3, 3]),
                                 quat=vec(quat(rest[bone, :3, :3])), gravcomp='1')
            bodies[bone] = body
            if d == 0 and segment > 0 and hasattr(c,'thumb_model'):
                axis=c.thumb_model.axes[segment]
                rv=R.from_matrix(rel).as_rotvec()
                theta=rv@axis
                if np.linalg.norm(rv-theta[:,None]*axis,axis=1).max()>1e-4:
                    raise ValueError('Reference distal thumb is not a calibrated hinge')
                values=theta[:,None];axes=axis[None]
                bounds=[(c.thumb_model.low[segment-1],c.thumb_model.high[segment-1])]
            elif d == 0:
                # Intrinsic XYZ is exactly Rx Ry Rz, matching same-body joints.
                values = R.from_matrix(rel).as_euler('XYZ')
                cone = np.deg2rad([66,53,63][segment])
                axes = np.eye(3)
                bounds = [(-cone,cone)]*3
            elif segment == 0:
                spread = np.arctan2(rel[:,2,1], rel[:,1,1])
                flex = np.arctan2(-rel[:,0,1], rel[:,0,0])
                values = np.stack([spread, flex*(1 if c.s=='R' else -1)],1)
                axes = np.array([[1,0,0], [0,0,1 if c.s=='R' else -1]])
                bounds = [(-np.deg2rad(10),np.deg2rad(10)),
                          (0,np.deg2rad(angular['MCP_max'][d-1]))]
            else:
                values = (np.arctan2(rel[:,1,0],rel[:,0,0]) *
                          (1 if c.s=='R' else -1))[:,None]
                axes = np.array([[0,0,1 if c.s=='R' else -1]])
                bounds = [(0,np.deg2rad(85 if segment==1 else 65))]
            for j,(axis,bound) in enumerate(zip(axes,bounds)):
                name = names[bone]+'_'+str(j)
                torque=[.8,.5,.25][segment] if torque_profile=='functional' else .18
                attrs=dict(name=name,type='hinge',axis=vec(axis),range=vec(bound),
                           armature='.00001',damping='.003')
                if torque_profile=='functional':attrs['actuatorfrcrange']=vec([-torque,torque])
                ET.SubElement(body,'joint',**attrs)
                ET.SubElement(actuators,'position',name=name+'_position',joint=name,
                              kp=str(finger_kp),forcerange=vec([-torque,torque]))
                ET.SubElement(actuators,'velocity',joint=name,kv=str(finger_kv),forcerange=vec([-torque,torque]))
                joint_values[name] = values[:,j]
                joint_bounds[name] = list(bound)
                joint_specs.append(dict(name=name,bone=bone,axis=axis.tolist(),
                                        actuator_torque_limit_Nm=torque,
                                        summed_joint_torque_limit_Nm=torque if torque_profile=='functional' else 2*torque))

    # Segment convex proxies derived from this character's actual skin. Vertices
    # are pulled back into their dominant bone's frame at the fitted grasp.
    reference = c.a
    points = whole_skin(G[reference:reference+1],c.sk)[0]
    dominant = c.sk.bones[c.sk.coeff[:,:,3].argmax(1)]
    minimum_weight=float(os.getenv('A1_PROXY_WEIGHT','0'))
    proxy_counts={}
    for bone, body in bodies.items():
        selected=dominant==bone
        if minimum_weight and bone!=c.w:
            column=int(np.flatnonzero(c.sk.bones==bone)[0])
            selected &= c.sk.coeff[:,column,3]>=minimum_weight
        proxy_counts[names[bone]]=int(selected.sum())
        local = (points[selected]-G[reference,bone,:3,3])@G[reference,bone,:3,:3]
        assert len(local)>=4, names[bone]
        local = local[ConvexHull(local).vertices]
        mesh = 'skin_'+names[bone]
        ET.SubElement(asset,'mesh',name=mesh,vertex=vec(local))
        ET.SubElement(body,'geom',name=mesh,type='mesh',mesh=mesh,
                      mass='.20' if bone==c.w else '.012',rgba='.8 .55 .4 1')
    obj = ET.SubElement(world,'body',name='object')
    ET.SubElement(obj,'freejoint',name='object_free')
    volumes={name:float(ConvexHull(piece).volume) for name,piece in pieces.items()}
    for name,piece in pieces.items():
        mesh='object_'+name
        ET.SubElement(asset,'mesh',name=mesh,vertex=vec(piece))
        ET.SubElement(obj,'geom',name=mesh,mesh=mesh,type='mesh',
                      mass=str(mass*volumes[name]/sum(volumes.values())),rgba='.1 .1 .1 1')
    path=out/'scene.xml'
    ET.ElementTree(root).write(path,encoding='unicode')
    mj=physics.mj
    model=mj.MjModel.from_xml_path(str(path)); data=mj.MjData(model)
    qref=np.tile(model.qpos0,(len(frames),1))
    targets=np.zeros((len(frames),model.nv))
    wrist_pos=[model.joint('wrist_'+str(i)).dofadr[0] for i in range(3)]
    wrist_qpos=[model.joint('wrist_'+str(i)).qposadr[0] for i in range(3)]
    qref[:,wrist_qpos]=G[frames,c.w,:3,3]
    targets[:,wrist_pos]=G[frames,c.w,:3,3]
    wr=model.joint('wrist_rotation'); wrq=int(wr.qposadr[0]); wrd=int(wr.dofadr[0])
    qref[:,wrq:wrq+4]=quat(G[frames,c.w,:3,:3])
    targets[:,wrd:wrd+3]=R.from_matrix(G[frames,c.w,:3,:3]).as_rotvec()
    fq=[];fd=[]
    for name,values in joint_values.items():
        joint=model.joint(name);q,d=int(joint.qposadr[0]),int(joint.dofadr[0])
        qref[:,q]=values;targets[:,d]=values;fq.append(q);fd.append(d)
    objq=int(model.joint('object_free').qposadr[0])
    qref[:,objq:objq+3]=T[:,:3,3];qref[:,objq+3:objq+7]=quat(T[:,:3,:3])
    compression=float(os.getenv('A1_PAD_COMPRESSION_M','0'))
    servo_delta=np.zeros((len(frames),len(fd)))
    if compression:
        # A motor position target can lie slightly beyond a rigid contact. The
        # solver's contact constraints then stop the actual finger and produce
        # bounded squeeze force. Do not move the object or the rendered mesh.
        # Long fingers share MCP/PIP/DIP increments; no spread noise is added.
        synergy=np.zeros((len(fd),12))
        for i,spec in enumerate(joint_specs):
            bone=spec['bone']
            digit,segment=np.argwhere(c.ids==bone)[0]
            if digit==0:synergy[i,i]=1
            elif spec['axis'][2]!=0 and (os.getenv('A1_LOAD_DIGIT_SYNERGY')!='1' or digit==1):
                # Precision pinch loads thumb/index. Applying the index's
                # force correction to all relaxed fingers caused ring/little
                # skin crossings without contributing object force.
                synergy[i,9+segment]=1
        fullpts=whole_skin(G[reference:reference+1],c.sk)[0]
        signed=c.field.query(fullpts[None],np.array([reference]))[0]
        patches=[]
        for digit in (0,1):
            ids=c.pads[digit];point=fullpts[ids[np.argsort(abs(signed[ids]))[:7]]].mean(0)
            bone=int(c.ids[digit,2]);local=(point-G[reference,bone,:3,3])@G[reference,bone,:3,:3]
            patches.append((bone,local))
        for i,f in enumerate(frames):
            data.qpos[:]=qref[i];mj.mj_forward(model,data);rows=[]
            for bone,local in patches:
                body=model.body(names[bone]).id
                pt=data.xpos[body]+data.xmat[body].reshape(3,3)@local
                gradient=np.array([(c.field.query((pt+.0003*a)[None,None],np.array([f]))[0,0]-
                                     c.field.query((pt-.0003*a)[None,None],np.array([f]))[0,0])/.0006
                                    for a in np.eye(3)])
                gradient=gradient/max(np.linalg.norm(gradient),1e-9)
                jac=np.zeros((3,model.nv));mj.mj_jac(model,data,jac,None,pt,body)
                rows.append(gradient@jac[:,fd]@synergy)
            J=np.array(rows)
            delta=J.T@np.linalg.solve(J@J.T+np.eye(2)*1e-7,-np.ones(2)*compression)
            servo_delta[i]=synergy@np.clip(delta,-.10,.10)
        servo_delta=smooth(servo_delta,2.,axis=0,mode='nearest')
        servo_delta*=ease((frames-c.a+18)/18)[:,None]
        targets[:,fd]+=servo_delta
        # Actuated targets still obey the same mechanical hinge ranges.
        for i,(name,bounds) in enumerate(joint_bounds.items()):
            targets[:,fd[i]]=np.clip(targets[:,fd[i]],*bounds)
    # Refuse export if the native-to-MuJoCo joint convention changed the pose.
    max_position=max_rotation=max_rotation_deg=0.;parity_worst=None
    for i in np.unique(np.linspace(0,len(frames)-1,11).astype(int)):
        data.qpos[:]=qref[i];mj.mj_kinematics(model,data)
        for bone in bodies:
            b=model.body(names[bone]).id
            max_position=max(max_position,np.linalg.norm(data.xpos[b]-G[frames[i],bone,:3,3]))
            max_rotation=max(max_rotation,np.linalg.norm(data.xmat[b].reshape(3,3)-G[frames[i],bone,:3,:3]))
            relative=R.from_matrix(data.xmat[b].reshape(3,3)).inv()*R.from_matrix(G[frames[i],bone,:3,:3])
            error_deg=float(np.rad2deg(relative.magnitude()))
            if error_deg>max_rotation_deg:parity_worst=dict(bone=names[bone],frame=int(frames[i]),rotation_deg=error_deg)
            max_rotation_deg=max(max_rotation_deg,error_deg)
    # The source bind/animation matrices are float32 and not perfectly
    # orthonormal. Compare normalized rotations in degrees, not shear error.
    assert max_position<2e-6 and max_rotation_deg<.01,(max_position,max_rotation_deg,parity_worst)
    pa=[i for i in range(model.nu) if model.actuator(i).name.endswith('_position')]
    pd=[int(model.joint(model.actuator_trnid[i,0]).dofadr[0]) for i in pa]
    objpose=np.concatenate([T[:,:3,3],R.from_matrix(T[:,:3,:3]).as_quat()],1)[:,None,:]
    scene=dict(frame_dt=1/30,substeps=20,sides=np.array(['right' if c.s=='R' else 'left']),
               body_names=np.array(['object']),targets0=targets,position_actuator=np.array(pa),
               position_actuator_dof=np.array(pd),wrist_pos_dof=np.array([wrist_pos]),
               wrist_ori_dof=np.array([np.arange(wrd,wrd+3)]),finger_dof=np.array([fd]),
               wrist_qpos=np.array([wrq]),wrist_kp=np.array([8.]),wrist_tau_max=np.array([2.]),
               action_clip=np.r_[[.025]*3,[.15]*3,[.12]*len(fd)],action_ema=.3,
               qpos_ref=qref,object_pose_ref=objpose,object_pose_reset=objpose[0],
               object_body=np.array([model.body('object').id]),
               wrist_body=np.array([model.body(names[c.w]).id]),
               scalar_q=np.array([*wrist_qpos,*fq,*range(objq,objq+3)]),
               scalar_group=np.array([0]*3+[1]*len(fq)+[2]*3),
               quat_q=np.array([wrq,objq+3]),quat_group=np.array([0,1]),
               vel_q=np.array([*wrist_qpos,*fq]),vel_dof=np.array([*wrist_pos,*fd]),
               articulation_q=np.array([],dtype=int),source_frames=frames,
               native_skin_support_bones=support_bones,
               native_skin_support_world=G[frames][:,support_bones],
               native_wrist_world_ref=G[frames,c.w],
               native_compression_target_delta=servo_delta)
    if os.getenv('A1_LOAD_DIGIT_SYNERGY')=='1':scene['native_active_digits']=np.array([0,1])
    np.savez_compressed(out/'scene.npz',**scene)
    sampled=[pad[np.linspace(0,len(pad)-1,min(36,len(pad))).astype(int)] for pad in c.pads]
    pad_vertices=np.unique(np.concatenate(sampled))
    selected_coeff=c.sk.coeff[pad_vertices]
    columns=np.flatnonzero(np.any(abs(selected_coeff)>1e-12,axis=(0,2)))
    body_ids=np.array([model.body(names[c.sk.bones[col]]).id for col in columns])
    native_contact=dict(coeff=selected_coeff[:,columns],body_ids=body_ids,
                        object_body=model.body('object').id,sdf=c.field.d,
                        sdf_lo=c.field.lo,sdf_scale=c.field.scale,source_frames=frames,
                        contact_start=c.a,
                        thumb_cmc_q=np.array([model.joint(names[int(c.ids[0,0])]+'_'+str(i)).qposadr[0] for i in range(3)]),
                        thumb_cmc_limit_rad=np.deg2rad(66),
                        long_flex_q=np.array([[model.joint(names[int(bone)]+('_1' if segment==0 else '_0')).qposadr[0]
                                              for segment,bone in enumerate(digit)] for digit in c.ids[1:]]))
    for i,pad in enumerate(sampled):native_contact['pad_'+str(i)]=np.searchsorted(pad_vertices,pad)
    np.savez_compressed(out/'native-contact.npz',**native_contact)
    meta=dict(task=key,event=event,object=c.ev['object'],source_worker=str(source),
              collision_probe=str(probe),collision_probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest(),
              source_worker_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              reference_grip=str(grip_path) if grip_path else None,
              reference_grip_sha256=hashlib.sha256(grip_path.read_bytes()).hexdigest() if grip_path else None,
              reference_mode='floating affordance proposal; whole-arm IK untested' if grip_path else 'existing native whole-arm candidate',
              source_object_sha256=hashlib.sha256(c.O.tobytes()).hexdigest(),
              source_frame_range=[start,end],official_camera_unchanged=True,
              joint_specs=joint_specs,joint_bounds=joint_bounds,
              kinematic_parity_max_m=max_position,kinematic_parity_rotation_matrix_error=max_rotation,
              kinematic_parity_rotation_max_deg=max_rotation_deg,
              mass_kg=mass,friction=.65,soft_finger_torsion_m=.0015,
              object_inertia_scope='uniform density over archived convex pieces; authored inertia unavailable',
              object_piece_volume_m3=volumes,
              finger_servo_kp_Nm_per_rad=finger_kp,finger_servo_kv=finger_kv,
              finger_torque_profile=torque_profile,
              finger_torque_scope='model controller bounds; not a subject-specific physiological calibration',
              fingertip_servo_compression_target_m=compression,
              load_digit_synergy=os.getenv('A1_LOAD_DIGIT_SYNERGY')=='1',
              passive_object=True,object_actuators=0,initial_velocity='zero',
              proxy_scope='dominant-bone native skin convex hulls; full native skin acceptance still required',
              proxy_minimum_bone_weight=minimum_weight,proxy_vertex_counts=proxy_counts,
              native_skin_frame_version=2,
              native_skin_support_policy='forearm-weighted palm follows the isolated wrist; rest-relative support for a static grasp proposal, episode-relative support for a whole-arm candidate; full-arm validation still required',
              scope='isolated acquisition and lift; receiver and torso absent',
              status='exported_not_accepted',mujoco_export_version=mj.__version__)
    if hasattr(c,'thumb_model'):meta['thumb_constraint']=c.thumb_model.recipe()
    (out/'export.json').write_text(json.dumps(meta,indent=2))
    print(out, 'frames',len(frames),'nq',model.nq,'nu',model.nu,'FK error',max_position,flush=True)


if __name__=='__main__':export(*sys.argv[1:])
