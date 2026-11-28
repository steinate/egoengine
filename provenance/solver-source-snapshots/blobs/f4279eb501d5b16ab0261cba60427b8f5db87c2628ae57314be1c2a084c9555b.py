"""Jointly solve the complete precontact path with finite-table and torso constraints.

Backward greedy IK cannot escape an elbow branch at the table edge. This
uses bounded joint-space cubic splines and fixed endpoint poses instead.
The loaded trajectory, source clock, object transforms and camera are fixed.
"""
from precision_motion import *
from scipy.interpolate import BSpline
from scipy.sparse import lil_matrix
from native_arm_surface import NativeArmSurface
from native_table import NativeTable
from native_hand_motion import interpolate_shapes
from native_hand_self import palm_hits
from torso_fit import meshes,cloud,clearance
from candidate_provenance import source_snapshot,file_receipt
from candidate_event import resolve_event


def run(key,seed,filename):
    snapshot,snapshot_sha=source_snapshot(dest/'affordance-review')
    c=PinchMotion(key,resolve_event(key,seed));out=dest/'affordance-review'/key
    cf=dict(np.load(out/seed));z=dict(np.load(out/filename));x=z['local'].astype(float).copy()
    original=x.copy();G=fk(x,parents,z['world_transform']);u,e,w=jids(c.s)
    table=NativeTable(key);f=np.arange(c.a+1);N=len(f);S=G[0,u,:3,3]
    receipt=read(out/(Path(seed).stem+'-gpu-reach-dense.json'))
    flex,dev=receipt['candidate_wrist_limits_deg'];roll=receipt['candidate_forearm_limit_deg']
    arm=[]
    for frame in f:
        target=x[frame,e,:3,:3]
        fit=least_squares(lambda p:(rest[e,:3,:3]@axisrot([1,0,0],np.deg2rad(p[0]))@axisrot(unit(rest[w,:3,3]),np.deg2rad(p[1]))-target).ravel(),[60,0])
        wr=R.from_matrix(rest[w,:3,:3].T@x[frame,w,:3,:3]).as_euler('ZYX',degrees=True)
        arm.append([*fit.x,wr[0],wr[2]])
    arm=np.array(arm)
    # A moving source basis reintroduces its jitter even when spline
    # corrections are smooth. Express the entire arm path in one basis.
    base=np.broadcast_to(G[0,u,:3,:3],(N,3,3))
    nclose=min(24,c.a//3);close=ease(np.clip((f-c.a+nclose)/nclose,0,1))
    shapes=interpolate_shapes(rest[c.ids,:3,:3],cf['open_shape'],cf['shape'],close,c.s)
    local=np.repeat(rest[None],N,axis=0);local[:,c.ids,:3,:3]=shapes
    B=np.repeat(c.station[None],N,axis=0)
    for j in c.ids.ravel():B[:,j]=B[:,parents[j]]@local[:,j]
    hand0=np.stack([c.sk.points(b) for b in B])*.001
    skin_stride=int(os.getenv('A1_APPROACH_SKIN_STRIDE','6'))
    # Optimize with distributed surface witnesses, then audit every vertex.
    # Full native clouds in every numerical Jacobian were prohibitively slow.
    witnesses=np.unique(np.r_[np.arange(0,hand0.shape[1],skin_stride),c.pads[0][::3],c.pads[1][::3]])
    hand0=hand0[:,witnesses]
    forearm=NativeArmSurface(meshes[c.s+'forearm'],parents,G[0],[u,e,w])
    Hclose=G[c.a,w];Hopen=Hclose@np.linalg.inv(cf['M'])@cf['open_M']
    P0=G[0,w,:3,3];R0=G[0,w,:3,:3]
    phase=np.clip(f/max(1,c.a-nclose),0,1)
    across=ease(np.clip((phase-.25)/.75,0,1));lift=ease(np.clip(phase/.4,0,1));lower=ease(np.clip((phase-.65)/.35,0,1))
    guide=P0+(Hopen[:3,3]-P0)*across[:,None]
    safe=max(table.top+.14,Hopen[2,3]+.1,P0[2])
    guide[:,2]=(P0[2]+(safe-P0[2])*lift)*(1-lower)+Hopen[2,3]*lower
    guide=guide*(1-close[:,None])+Hclose[:3,3]*close[:,None]
    orientation=sequence_slerp(np.broadcast_to(R0,(N,3,3)),np.broadcast_to(Hopen[:3,:3],(N,3,3)),ease(phase)[:,None])
    orientation=sequence_slerp(orientation,np.broadcast_to(Hclose[:3,:3],(N,3,3)),close[:,None])
    spine=G[f,names.index('Spine02')]
    knots=np.r_[np.repeat(0.,4),np.arange(12,N-1,12),np.repeat(float(N-1),4)]
    basis=BSpline.design_matrix(f,knots,3).toarray();C=basis.shape[1]
    initial=np.c_[matrot(G[f,u,:3,:3]@tr(base)),arm]
    coeff=np.linalg.lstsq(basis,initial,rcond=None)[0]
    lo=np.array([-3.14]*3+[32,-roll,-flex,-dev]);hi=np.array([3.14]*3+[126,roll,flex,dev])
    coeff=np.clip(coeff,lo+1e-6,hi-1e-6);coeff[0]=initial[0];coeff[-1]=initial[-1]
    # Repeated first controls enforce zero start velocity. Match the recorded
    # loaded arm's entry derivative, without changing any loaded frame.
    coeff[1]=coeff[0]
    next_frame=min(c.a+1,len(x)-1)
    next_el=least_squares(lambda p:(rest[e,:3,:3]@axisrot([1,0,0],np.deg2rad(p[0]))@axisrot(unit(rest[w,:3,3]),np.deg2rad(p[1]))-x[next_frame,e,:3,:3]).ravel(),arm[-1,:2]).x
    next_wr=R.from_matrix(rest[w,:3,:3].T@x[next_frame,w,:3,:3]).as_euler('ZYX',degrees=True)
    next_parameters=np.r_[matrot(G[next_frame,u,:3,:3]@base[0].T),next_el,next_wr[0],next_wr[2]]
    desired_previous=coeff[-1]-(next_parameters-initial[-1])*(knots[-1]-knots[-5])/3
    coeff[-2]=np.clip(desired_previous,lo,hi)
    # At a hinge limit the incoming velocity may not equal an already recorded
    # outgoing velocity. Respect the hard limit and expose the mismatch for
    # acceleration validation; never widen the joint range to join the clips.
    derivative_clipped=np.flatnonzero(abs(coeff[-2]-desired_previous)>1e-6)
    others=[Field(p) for p in (dest/'fields/a1-hoi-quality'/key/'objects').glob('*/field.npz') if p.parent.name!=c.ev['object']]

    def pose(t):
        cc=coeff.copy();cc[2:-2]=t.reshape(C-4,7);p=basis@cc
        U=mats(p[:,:3])@base;b,r,fl,de=np.deg2rad(p[:,3:].T)
        el=rest[e,:3,:3]@axisrot([1,0,0],b)@axisrot(unit(rest[w,:3,3]),r)
        wr=rest[w,:3,:3]@axisrot([0,0,1],fl)@axisrot([1,0,0],de)
        E=S+mv(U,rest[e,:3,3]);P=E+mv(U@el,rest[w,:3,3]);H=U@el@wr
        return p,U,el,wr,E,P,H

    def residual(t):
        p,U,el,wr,E,P,H=pose(t)
        mats0=np.empty((N,3,3,4));mats0[:,0,:,:3]=U;mats0[:,0,:,3]=S
        mats0[:,1,:,:3]=U@el;mats0[:,1,:,3]=E;mats0[:,2,:,:3]=H;mats0[:,2,:,3]=P
        F=forearm.points(mats0,np.zeros(3));hand=hand0@tr(H)+P[:,None]
        points=np.concatenate([F,hand],axis=1)
        body=np.minimum(clearance(points,spine)-.010,0)*24000
        table_sd=np.minimum(table.query(points).min(1)-.003,0)*18000
        sd=c.field.query(hand,f)*1000
        object_sd=np.minimum(sd.min(1)+1.-2*(1-close),0)*14
        scene=np.zeros(N)
        for field in others:scene=np.minimum(scene,field.query(points,f).min(1)-.002)
        orient=matrot(tr(orientation)@H)*(70+150*close[:,None])
        raised=np.maximum(E[:,2]-np.minimum(S[2],P[:,2])-.02,0)*500
        per=np.c_[(P-guide)*1200,orient,body,table_sd,object_sd,scene*14000,raised,p[:,:3]*2]
        temporal=np.c_[np.diff(p,axis=0)*[12,12,12,.2,.4,.3,.3],np.diff(E,axis=0)*70,
            np.maximum(np.linalg.norm(np.diff(E,axis=0),axis=1)-.0065,0)*5000]
        acceleration=np.c_[np.diff(P,n=2,axis=0)*150,np.diff(p,n=2,axis=0)*[20,20,20,.5,.6,.5,.5]]
        return np.r_[per.ravel(),temporal.ravel(),acceleration.ravel()]
    per_size=14;tem_size=11;acc_size=10
    pat=lil_matrix((per_size*N+tem_size*(N-1)+acc_size*(N-2),7*(C-4)),dtype=int)
    def cols(start,count):
        ids=np.flatnonzero(np.any(basis[start:start+count,2:-2]!=0,axis=0))
        return (ids[:,None]*7+np.arange(7)).ravel()
    for i in range(N):pat[per_size*i:per_size*(i+1),cols(i,1)]=1
    off=per_size*N
    for i in range(N-1):pat[off+tem_size*i:off+tem_size*(i+1),cols(i,2)]=1
    off+=tem_size*(N-1)
    for i in range(N-2):pat[off+acc_size*i:off+acc_size*(i+1),cols(i,3)]=1
    fit=least_squares(residual,coeff[2:-2].ravel(),bounds=(np.tile(lo,C-4),np.tile(hi,C-4)),jac_sparsity=pat.tocsr(),x_scale='jac',max_nfev=120,ftol=1e-5,verbose=2)
    p,U,el,wr,E,P,H=pose(fit.x)
    x[:c.a,u,:3,:3]=tr(G[:c.a,parents[u],:3,:3])@U[:-1]
    x[:c.a,e,:3,:3]=el[:-1];x[:c.a,w,:3,:3]=wr[:-1];x[:c.a,c.ids,:3,:3]=shapes[:-1]
    assert np.array_equal(x[c.a:],original[c.a:])
    assert np.array_equal(x[:,:,:3,3],original[:,:,:3,3])
    g=fk(x,parents,z['world_transform']);q,bad=limits(x,g,c.s)
    report=dict(status='candidate_not_accepted',cost=fit.cost,nfev=fit.nfev,optimization_skin_stride=skin_stride,validation_skin_stride=1,
        candidate_input=file_receipt(out/filename),grasp_input=file_receipt(out/seed),
        native_finger_cross_frames=np.flatnonzero(hits_all(g,c.sk)).tolist(),native_palm_cross_frames=np.flatnonzero(palm_hits(g,c.sk)).tolist(),
        bad_frames=int(bad.sum()),body_depth_mm=float(max(0,-clearance(cloud(g,c.s,1),g[:,names.index('Spine02')]).min())*1000),
        approach_table_proxy_depth_mm=float(max(0,-table.query(cloud(g[:c.a],c.s,1)).min())*1000),
        elbow=q['肘横移'],motion=motion(g,x)[c.s],peak_joint_step_deg=max(peakrot(x[:,j,:3,:3]) for j in [u,e,w,*c.ids.ravel()]),
        loaded_frames_unchanged=True,body_and_bone_translations_unchanged=True)
    report['rotation_basis']='constant original shoulder orientation'
    report['endpoint_velocity_constraints']='stationary start; bounded loaded entry derivative'
    report['entry_derivative_clipped_parameters']=derivative_clipped.tolist()
    report['source_snapshot'],report['source_snapshot_sha256']=snapshot,snapshot_sha
    name=Path(filename).stem+'-global-approach';np.savez_compressed(out/(name+'.npz'),**dict(z,local=x.astype(z['local'].dtype)))
    (out/(name+'.json')).write_text(json.dumps(report,indent=2));print(report,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
