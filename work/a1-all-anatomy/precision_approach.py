"""Plan an open-pad approach before the immutable recorded contact interval.

The loaded trajectory is not changed. A fixed shoulder and bounded native
arm joints solve an elevated approach, then close at the measured shaft.
This is a candidate generator; both scene collision and passive acquisition
must still pass. It never updates a published worker.npz.
"""
from precision_motion import *
from torso_fit import cloud, clearance
from candidate_event import resolve_event


def run(key,seed,filename):
    c=PinchMotion(key,resolve_event(key,seed));out=dest/'affordance-review'/key;cf=dict(np.load(out/seed))
    reach=np.load(out/(Path(seed).stem+'-gpu-reach.npz'))
    receipt=read(out/(Path(seed).stem+'-gpu-reach-dense.json'))
    wrist_flex,wrist_dev=receipt.get('candidate_wrist_limits_deg',[28,14])
    forearm=receipt.get('candidate_forearm_limit_deg',48)
    source=dict(np.load(out/filename));x=source['local'].astype(float).copy();W=source['world_transform']
    table_proxy=None
    if os.getenv('A1_NATIVE_TABLE')=='1':
        from native_table import NativeTable
        table_proxy=NativeTable(key)
    G=fk(x,parents,W);u,e,w=jids(c.s);S=G[0,u,:3,3];start=max(0,c.a-140)
    close_frame=max(start+1,c.a-24);Hclose=G[c.a,w];nominal=c.O[c.a]@cf['M']
    # Transfer the aperture's wrist offset through the realized closed hand.
    Hopen=Hclose@np.linalg.inv(nominal)@(c.O[c.a]@cf['open_M'])
    # The generic preblend already moves toward the object before `start`.
    # Its intermediate wrist can sit below the tabletop. A new obstacle-aware
    # approach must begin at the actual idle pose, not that preblended state.
    idle_frame=0 if table_proxy is not None else start
    P0=G[idle_frame,w,:3,3];R0=G[idle_frame,w,:3,:3]
    F=c.field;cloud0=np.argwhere(F.d<0)/F.scale+F.lo
    floor=float((cloud0@c.O[c.a,:3,:3].T+c.O[c.a,:3,3])[:,2].min())
    # Start at the accepted loaded branch and work backwards. Forward greedy
    # IK could reach a different elbow branch and snap when contact began.
    first=G[c.a,u,:3,:3];arm=reach['arm'][0,0].copy();reports=[]
    shoulder_step=float(os.getenv('A1_APPROACH_SHOULDER_STEP_RAD','.02'))
    arm_step=float(os.getenv('A1_APPROACH_ARM_STEP_DEG','2'))
    for f in range(c.a-1,start-1,-1):
        blend=float(ease(np.clip((f-start)/(close_frame-start),0,1)))
        close=float(ease(np.clip((f-close_frame)/(c.a-close_frame),0,1)))
        P=P0+(Hopen[:3,3]-P0)*blend
        P[2]+=.09*np.sin(np.pi*blend)
        if table_proxy is not None:
            phase=np.clip((f-start)/(close_frame-start),0,1)
            across=float(ease(np.clip((phase-.25)/.75,0,1)))
            lift=float(ease(np.clip(phase/.4,0,1)))
            lower=float(ease(np.clip((phase-.65)/.35,0,1)))
            P=P0+(Hopen[:3,3]-P0)*across
            safe=max(table_proxy.top+.14,Hopen[2,3]+.10,P0[2])
            P[2]=(P0[2]+(safe-P0[2])*lift)*(1-lower)+Hopen[2,3]*lower
        P=P*(1-close)+Hclose[:3,3]*close
        H=sequence_slerp(R0[None],Hopen[:3,:3][None],np.array([[blend]]))[0]
        H=sequence_slerp(H[None],Hclose[:3,:3][None],np.array([[close]]))[0]
        sh=qslerp(cf['open_shape'],cf['shape'],close)
        if hasattr(c,'thumb_model'):
            from native_hand_motion import interpolate_shapes
            sh=interpolate_shapes(rest[c.ids,:3,:3],cf['open_shape'],cf['shape'],[close],c.s)[0]
        local=rest.copy();local[c.ids,:3,:3]=sh;B=c.station.copy()
        for j in c.ids.ravel():B[j]=B[parents[j]]@local[j]
        vertices=c.sk.points(B)*.001
        def pose(t):
            U=mats(t[:3])@first;b,r,flex,dev=np.deg2rad(t[3:])
            el=rest[e,:3,:3]@axisrot([1,0,0],b)@axisrot(unit(rest[w,:3,3]),r)
            wr=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
            E=S+U@rest[e,:3,3];Q=E+U@el@rest[w,:3,3];R=U@el@wr
            return U,el,wr,E,Q,R
        def residual(t):
            U,el,wr,E,Q,R=pose(t);v=vertices@R.T+Q
            d=c.sd((v-c.O[f,:3,3])@c.O[f,:3,:3]*1000)
            # Before closure maintain an actual 2 mm aperture to the object.
            gap=2*(1-close)-.8*close
            orient=matrot(H.T@R)*(80+300*close)
            table=np.minimum(np.sort(v[:,2]-floor)[:30]-.0005,0)*2000*blend
            trial=x[f:f+1].copy()
            trial[0,u,:3,:3]=G[f,parents[u],:3,:3].T@U
            trial[0,e,:3,:3]=el;trial[0,w,:3,:3]=wr;trial[0,c.ids,:3,:3]=sh
            gg=fk(trial,parents,W)
            arm_cloud=cloud(gg,c.s,2)
            body=min(0.,float(clearance(arm_cloud,gg[:,names.index('Spine02')])[0])-.008)*20000
            arm_table=0. if table_proxy is None else min(0.,table_proxy.query(arm_cloud).min()-.003)*16000
            return np.r_[(Q-P)*3500,orient,np.minimum(np.sort(d)[:20]-gap,0)*4,
                         table,body,arm_table,t[:3]*12,max(0,np.linalg.norm(t[:3])-shoulder_step)*5000,(t[3:]-arm)*.08]
        lo=np.r_[[-shoulder_step]*3,np.maximum([32,-forearm,-wrist_flex,-wrist_dev],arm-arm_step)]
        hi=np.r_[[shoulder_step]*3,np.minimum([126,forearm,wrist_flex,wrist_dev],arm+arm_step)]
        fit=least_squares(residual,np.r_[[0.,0.,0.],np.clip(arm,lo[3:]+.00001,hi[3:]-.00001)],bounds=(lo,hi),max_nfev=55,diff_step=.0005,x_scale='jac')
        U,el,wr,E,Q,R=pose(fit.x);first=U;arm=fit.x[3:]
        x[f,u,:3,:3]=G[f,parents[u],:3,:3].T@U;x[f,e,:3,:3]=el;x[f,w,:3,:3]=wr;x[f,c.ids,:3,:3]=sh
        reports.append(dict(frame=f,wrist_error_mm=float(np.linalg.norm(Q-P)*1000),orientation_error_deg=float(np.linalg.norm(matrot(H.T@R))*180/np.pi)))
    for j in [u,e,w]:
        amount=ease(np.arange(start)/max(1,start))
        x[:start,j,:3,:3]=sequence_slerp(np.broadcast_to(x[0,j,:3,:3],(start,3,3)),np.broadcast_to(x[start,j,:3,:3],(start,3,3)),amount[:,None])
    # The hand remains open while resting at the side.
    x[:start,c.ids,:3,:3]=cf['open_shape']
    g=fk(x,parents,W);ff=np.arange(c.a);d=c.field.query(whole_skin(g[ff],c.sk),ff)*1000
    policy=dict(wrist_flex=[-max(30,wrist_flex),max(30,wrist_flex)],wrist_dev=[-max(15,wrist_dev),max(15,wrist_dev)])
    policy['forearm']=[-max(50,forearm),max(50,forearm)]
    q,bad=limits(x,g,c.s,policy);bits=hits_all(g,c.sk)
    name=Path(filename).stem+'-approach'+os.getenv('A1_APPROACH_TAG','');np.savez_compressed(out/(name+'.npz'),**dict(source,local=x.astype(source['local'].dtype)))
    info=dict(status='candidate_requires_passive_and_visual_validation',source_sha256=hashlib.sha256((out/filename).read_bytes()).hexdigest(),
              reports=reports,precontact_max_depth_mm=float(max(0,-d.min())),cross_frames=np.flatnonzero(bits).tolist(),
              bad_frames=int(bad.sum()),elbow=q['肘横移'],motion=motion(g,x)[c.s],
              shoulder_step_rad=shoulder_step,arm_step_deg=arm_step,
              peak_joint_step_deg=max(peakrot(x[:,j,:3,:3]) for j in [*jids(c.s),*c.ids.ravel()]))
    info['torso_max_mm']={s:float(max(0,-clearance(cloud(g,s,2),g[:,names.index('Spine02')]).min())*1000) for s in 'LR'}
    if table_proxy is not None:info['finite_table_proxy_depth_mm']=float(max(0,-table_proxy.query(cloud(g[:c.a],c.s,1)).min())*1000)
    (out/(name+'.json')).write_text(json.dumps(info));print({k:v for k,v in info.items() if k!='reports'},flush=True)


if __name__=='__main__':run(*sys.argv[1:])
