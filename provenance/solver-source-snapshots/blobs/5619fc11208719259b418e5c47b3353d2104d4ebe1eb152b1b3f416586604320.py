"""Refine every recorded frame from global GPU reach; never interpolate through contact unchecked."""
from precision_motion import *
from scipy.interpolate import PchipInterpolator, BSpline
from scipy.sparse import lil_matrix
from torso_fit import meshes, clearance
from native_arm_surface import NativeArmSurface
from candidate_event import resolve_event


def run(key,seed):
    from candidate_provenance import source_snapshot,file_receipt
    snapshot,snapshot_sha=source_snapshot(dest/'affordance-review')
    c=PinchMotion(key,resolve_event(key,seed));out=dest/'affordance-review'/key;cf=dict(np.load(out/seed))
    table_proxy=None
    if os.getenv('A1_NATIVE_TABLE')=='1':
        from native_table import NativeTable
        table_proxy=NativeTable(key)
    path=out/(Path(seed).stem+'-gpu-reach.npz');z=dict(np.load(path))
    if not (out/(path.stem+'-sparse.npz')).exists():np.savez_compressed(out/(path.stem+'-sparse.npz'),**z)
    f=np.arange(c.a,c.b);N=len(f);u,e,w=jids(c.s);side=1 if c.s=='R' else -1
    best=int(np.argmin(z['loss']));S=z['S'][best];O=c.O[f]
    standing=c.seed_pose(dict(cf,stance_reference=S))
    standing[:,c.ids,:3,:3]=cf['shape']
    static=fk(standing[:1],parents,c.z['world_transform'])[0]
    spine=np.broadcast_to(static[names.index('Spine02')],(N,4,4))
    active=[u,e,w]
    # The rendered sleeve has only a few hundred vertices. Striding it missed
    # table-edge penetration between optimizer witnesses; keep them all.
    forearm_surface=NativeArmSurface(meshes[c.s+'forearm'],parents,static,active)
    contact_count=len(cf['targets'])
    hand_ids=np.unique(np.concatenate([np.arange(0,len(c.sk.coeff),12),*c.pads[:contact_count],c.palm]))
    hand_surface=NativeArmSurface(meshes[c.s+'hand'][hand_ids],parents,static,active)
    pad_ids=[np.flatnonzero(np.isin(hand_ids,p)) for p in c.pads[:contact_count]]
    palm_ids=np.flatnonzero(np.isin(hand_ids,c.palm))
    camera=np.load(c.p/c.row['recorded_view']/'extrinsics.npz')['T_world_from_camera_cv'][f,:3,3]
    pinch_center=cf['targets'][:2].mean(0)*.001
    pinch_axis=unit(cf['targets'][0]-cf['targets'][1])
    focus=mv(O[:,:3,:3],pinch_center)+O[:,:3,3]
    ray=unit(focus-camera);raylen=np.linalg.norm(focus-camera,axis=1)
    obstacles=[Field(p) for p in (dest/'fields/a1-hoi-quality'/key/'objects').glob('*/field.npz')
               if p.parent.name!=c.ev['object']]
    support=float(((np.argwhere(c.field.d<0)/c.field.scale+c.field.lo)@c.O[c.a,:3,:3].T+c.O[c.a,:3,3])[:,2].min())
    initial=np.c_[PchipInterpolator(z['frames'],z['arm'][best],axis=0)(f),
                  PchipInterpolator(z['frames'],np.rad2deg(z['azimuth'][best]))(f),
                  PchipInterpolator(z['frames'],np.rad2deg(z['pad_roll'][best]))(f) if 'pad_roll' in z else np.zeros(N)]
    compliance=float(os.getenv('A1_ORIENTATION_COMPLIANCE_FRAMES','0'))
    hand_reference=O[:,:3,:3]
    if compliance:
        # Only an initial hand-orientation reference is filtered. Original
        # object transforms, contact SDF queries, camera and clock stay exact.
        # Locking the whole arm to tiny object rocking amplified it by the
        # shoulder-to-wrist lever arm and caused millimetre-scale hand shakes.
        quaternion=R.from_matrix(hand_reference).as_quat()
        for i in range(1,N):
            if quaternion[i-1]@quaternion[i]<0:quaternion[i]*=-1
        quaternion=smooth(quaternion,compliance,axis=0,mode='nearest')
        hand_reference=R.from_quat(quaternion).as_matrix()
    local_center=cf['M'][:3,:3].T@(pinch_center-cf['M'][:3,3])
    def pose(p,offset):
        bend,roll,flex,dev,az,beta=np.deg2rad(p.T)
        el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(unit(rest[w,:3,3]),roll)
        wr=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
        R=mats(cf['object_axis']*az[:,None]);B=mats(pinch_axis*beta[:,None]);Q=R@B@cf['M'][:3,:3]
        H=hand_reference@Q;U=H@tr(wr)@tr(el)
        E=S+offset+mv(U,rest[e,:3,3]);P=E+mv(U@el,rest[w,:3,3])
        local=mv(R,mv(B,cf['M'][:3,3]-pinch_center)+pinch_center-cf['section'])+cf['section']
        target=mv(O[:,:3,:3],local)+O[:,:3,3]
        if compliance:
            center=mv(R,pinch_center-cf['section'])+cf['section']
            target=mv(O[:,:3,:3],center)+O[:,:3,3]-mv(H,local_center)
        return U,el,wr,E,P,target,tr(O[:,:3,:3])@H
    spline_step=int(os.getenv('A1_ARM_SPLINE_STEP','0'))
    if spline_step:
        knots=np.r_[np.repeat(0.,4),np.arange(spline_step,N-1,spline_step),np.repeat(float(N-1),4)]
        basis=BSpline.design_matrix(np.arange(N),knots,3).toarray()
        initial_coeff=np.linalg.lstsq(basis,initial,rcond=None)[0]
    else:
        basis=None;initial_coeff=initial
    C=len(initial_coeff)
    def unpack(t):
        coeff=t[:-3].reshape(C,6)
        return coeff if basis is None else basis@coeff,t[-3:]
    def residual(t):
        p,offset=unpack(t);U,el,wr,E,P,target,Q=pose(p,offset)
        H=O[:,:3,:3]@Q
        G=np.empty((N,3,3,4));G[:,0,:,:3]=U;G[:,0,:,3]=S+offset
        G[:,1,:,:3]=U@el;G[:,1,:,3]=E;G[:,2,:,:3]=H;G[:,2,:,3]=P
        forearm=forearm_surface.points(G,offset);hand=hand_surface.points(G,offset)
        sp=spine.copy();sp[:,:3,3]+=offset
        body=np.minimum(clearance(np.concatenate([forearm,hand],axis=1),sp)-.004,0)*5000
        scene=np.zeros(N)
        for field in obstacles:scene=np.minimum(scene,field.query(hand,f).min(1)+.0005)
        table=np.minimum(hand[:,:,2].min(1)-support-.0005,0)[:,None]
        if table_proxy is not None:
            table_distance=table_proxy.query(np.concatenate([forearm,hand],axis=1))
            # Multiple witnesses avoid alternating between a single worst
            # point on opposite sides of a thin tabletop component.
            table=np.c_[table,np.minimum(np.sort(table_distance,axis=1)[:,:4]-.003,0)]
        signed=c.field.query(hand,f)*1000
        contact=np.stack([np.sort(abs(signed[:,ids]),axis=1)[:,:5].mean(1)*4 for ids in pad_ids],1)
        penetration=np.minimum(signed.min(1)+1.,0)*float(os.getenv('A1_DENSE_PENETRATION_WEIGHT','8'))
        # Keep forearm sleeves and palm out of the official camera's line of
        # sight to the interaction, without moving or hiding camera geometry.
        centers=E[:,None]+np.linspace(0,1,7)[None,:,None]*(P-E)[:,None]
        centers=np.concatenate([centers,hand[:,palm_ids].mean(1)[:,None]],1)
        radii=np.r_[np.linspace(.065,.04,7),.035]
        delta=centers-camera[:,None];along=(delta*ray[:,None]).sum(2)
        distance=np.linalg.norm(delta-ray[:,None]*along[:,:,None],axis=2)
        # A hard on/off visibility test previously created a discontinuous
        # objective and encouraged an elbow jump at the end of the ray.
        gate=ease(np.clip(along/.025,0,1))*ease(np.clip((raylen[:,None]-.025-along)/.025,0,1))
        occlusion=(np.minimum(distance-radii,0)*gate).min(1)*float(os.getenv('A1_CAMERA_CONTACT_OCCLUSION_WEIGHT','6000'))
        raised=np.maximum(E[:,2]-np.maximum(S[2]+offset[2],P[:,2])-.025,0)*120
        if os.getenv('A1_REACH_ALIGNED_GRASP')=='1':
            raised=np.maximum(E[:,2]-np.minimum(S[2]+offset[2],P[:,2])-.015,0)*1500
        per=np.c_[(P-target)*4000,np.minimum((E-S-offset)@c.lateral_axis*side+.005,0)*200,
                  raised,(p-initial)*.006,
                  body,scene*5000,table*float(os.getenv('A1_TABLE_CLEARANCE_WEIGHT','5000')),contact,penetration,occlusion]
        # World-space first/second derivatives: small compliance is allowed
        # only if the resulting full native surface-contact checks pass.
        dE=np.diff(E,axis=0);acc=np.diff(P,n=2,axis=0)
        dU=np.diff(U,axis=0)
        temporal=np.c_[np.diff(p,axis=0)*[.15,.6,.3,.4,.4,.4],dE*25,
                       np.maximum(np.linalg.norm(dE,axis=1)-.0075,0)*1300,
                       dU.reshape(-1,9)*8,
                       np.maximum(np.linalg.norm(dU,axis=(1,2))-np.sqrt(2)*np.deg2rad(4),0)*120]
        acceleration=np.c_[acc*60,np.maximum(np.linalg.norm(acc,axis=1)-.012,0)*1200,
                           np.diff(p,n=2,axis=0)*[.2,.6,.3,.3,.3,.3]]
        return np.r_[per.ravel(),temporal.ravel(),acceleration.ravel(),offset*80]
    per_size=16+contact_count+(4 if table_proxy is not None else 0)
    pat=lil_matrix((per_size*N+20*(N-1)+10*(N-2)+3,6*C+3),dtype=int)
    def columns(start,count):
        ids=np.arange(start,start+count) if basis is None else np.flatnonzero(np.any(basis[start:start+count]!=0,axis=0))
        return (ids[:,None]*6+np.arange(6)).ravel()
    for i in range(N):pat[per_size*i:per_size*(i+1),columns(i,1)]=1
    for i in range(N-1):pat[per_size*N+20*i:per_size*N+20*(i+1),columns(i,2)]=1
    off=per_size*N+20*(N-1)
    for i in range(N-2):pat[off+10*i:off+10*(i+1),columns(i,3)]=1
    pat[:per_size*N,-3:]=1;pat[-3:,-3:]=1
    wrist_flex=float(os.getenv('A1_CANDIDATE_WRIST_FLEX_DEG','28'))
    wrist_dev=float(os.getenv('A1_CANDIDATE_WRIST_DEV_DEG','14'))
    forearm_limit=float(os.getenv('A1_CANDIDATE_FOREARM_DEG','48'))
    beta_limit=float(os.getenv('A1_PINCH_ROLL_LIMIT_DEG','20')) if os.getenv('A1_ROLLING_PINCH')=='1' else .0001
    lo=np.tile([32,-forearm_limit,-wrist_flex,-wrist_dev,-169,-beta_limit],C);hi=np.tile([126,forearm_limit,wrist_flex,wrist_dev,169,beta_limit],C)
    if 'camera' in seed:
        azimuth_limit=float(os.getenv('A1_GRASP_AZIMUTH_DEG','20'))
        lo.reshape(C,6)[:,4]=-azimuth_limit;hi.reshape(C,6)[:,4]=azimuth_limit
    stance_bound=np.array([.20,.20,float(os.getenv('A1_STANCE_VERTICAL_RANGE_M','.025'))]) if os.getenv('A1_FREE_STANCE')=='1' else np.array([.035,.035,.025])
    lo=np.r_[lo,-stance_bound];hi=np.r_[hi,stance_bound]
    # Repeated refinements must not accumulate a fresh downward translation.
    # Anchor the total vertical envelope to the original grasp-fit stance.
    vertical_envelope=float(os.getenv('A1_TOTAL_STANCE_VERTICAL_RANGE_M','.05'))
    vertical_up=float(os.getenv('A1_TOTAL_STANCE_VERTICAL_UP_M',str(vertical_envelope)))
    lo[-1]=max(lo[-1],cf['stance_reference'][2]-vertical_envelope-S[2])
    hi[-1]=min(hi[-1],cf['stance_reference'][2]+vertical_up-S[2])
    if lo[-1]>=hi[-1]:raise ValueError('Input stance outside the allowed original vertical envelope')
    result=least_squares(residual,np.clip(np.r_[initial_coeff.ravel(),[0.,0.,0.]],lo+.00001,hi-.00001),bounds=(lo,hi),jac_sparsity=pat.tocsr(),max_nfev=160,x_scale='jac',ftol=1e-5)
    p,offset=unpack(result.x);U,el,wr,E,P,target,Q=pose(p,offset)
    result_data=dict(loss=np.array([result.cost]),arm=p[None,:,:4],azimuth=np.deg2rad(p[None,:,4]),pad_roll=np.deg2rad(p[None,:,5]),
                     Q=Q[None],U=U[None],el=el[None],wrist=wr[None],S=(S+offset)[None],E=E[None],P=P[None],target=target[None],
                     actual=((P-O[:,:3,3])[:,None]@O[:,:3,:3]).squeeze(1)[None],frames=f,
                     input_sha256=hashlib.sha256((out/(path.stem+'-sparse.npz')).read_bytes()).hexdigest(),
                     solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    np.savez_compressed(path,**result_data)
    report=dict(cost=result.cost,nfev=result.nfev,gap_max_mm=float(np.linalg.norm(P-target,axis=1).max()*1000),
                source_contactopt_seed=best,status='requires_native_validation',
                temporal_parameterization='cubic_bspline' if spline_step else 'per_frame',
                spline_step_frames=spline_step,
                hand_orientation_reference_sigma_frames=compliance,
                source_object_pose_modified=False,
                candidate_wrist_limits_deg=[wrist_flex,wrist_dev],legacy_limits_unchanged=True,
                candidate_forearm_limit_deg=forearm_limit,
                static_stance_offset_m=offset.tolist(),
                original_stance_vertical_envelope_m=vertical_envelope,
                original_stance_upward_envelope_m=vertical_up,
                finite_table_proxy_used=table_proxy is not None,
                forearm_skin_stride=1,table_component_witnesses=4 if table_proxy is not None else 0,
                table_clearance_weight=float(os.getenv('A1_TABLE_CLEARANCE_WEIGHT','5000')),
                pinch_roll_limit_deg=beta_limit,
                penetration_weight=float(os.getenv('A1_DENSE_PENETRATION_WEIGHT','8')),
                camera_contact_occlusion_weight=float(os.getenv('A1_CAMERA_CONTACT_OCCLUSION_WEIGHT','6000')),
                source_snapshot=snapshot,source_snapshot_sha256=snapshot_sha,
                grasp_recipe=file_receipt(out/seed),
                acceleration_max_mm_frame2=float(np.linalg.norm(np.diff(P,n=2,axis=0),axis=1).max()*1000))
    (out/(path.stem+'-dense.json')).write_text(json.dumps(report));print(report,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
