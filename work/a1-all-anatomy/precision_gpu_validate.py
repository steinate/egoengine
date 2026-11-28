"""Rebuild every original frame from GPU reach output and audit native geometry."""
from precision_motion import *
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
from torso_fit import cloud, clearance
from native_hand_self import palm_hits
from thumb_constraints import NativeThumb
from candidate_event import resolve_event


def run(key,seed):
    c=PinchMotion(key,resolve_event(key,seed));out=dest/'affordance-review'/key;cf=dict(np.load(out/seed))
    solved=dict(np.load(out/(Path(seed).stem+'-gpu-reach.npz')))
    receipt=read(out/(Path(seed).stem+'-gpu-reach-dense.json'))
    flex,dev=receipt.get('candidate_wrist_limits_deg',[28,14])
    policy=dict(wrist_flex=[-max(30,flex),max(30,flex)],wrist_dev=[-max(15,dev),max(15,dev)])
    forearm=max(50,receipt.get('candidate_forearm_limit_deg',48))
    policy['forearm']=[-forearm,forearm]
    for ix in np.argsort(solved['loss'])[:3]:
        frames=np.arange(c.a,c.b);knots=solved['frames'];S=solved['S'][ix]
        x=c.seed_pose(dict(cf,stance_reference=S));g=fk(x,parents,c.z['world_transform'])
        u,e,w=jids(c.s);pars=PchipInterpolator(knots,solved['arm'][ix],axis=0)(frames)
        Q=Slerp(knots,Rotation.from_matrix(solved['Q'][ix]))(frames).as_matrix()
        bend,roll,flex,dev=np.deg2rad(pars.T)
        el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(unit(rest[w,:3,3]),roll)
        wr=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
        U=c.O[frames,:3,:3]@Q@tr(wr)@tr(el)
        x[frames,u,:3,:3]=tr(g[frames,parents[u],:3,:3])@U
        x[frames,e,:3,:3]=el;x[frames,w,:3,:3]=wr
        x[:,c.ids,:3,:3]=cf['shape']
        pre=np.arange(c.a);amount=ease((pre-max(0,c.a-140))/min(c.a,140))
        for j in [u,e,w]:
            idle=x[0,j,:3,:3].copy();x[:c.a,j,:3,:3]=sequence_slerp(np.broadcast_to(idle,(c.a,3,3)),np.broadcast_to(x[c.a,j,:3,:3],(c.a,3,3)),amount[:,None])
            x[c.b:,j,:3,:3]=x[c.b-1,j,:3,:3]
        if 'open_shape' in cf:
            close=ease((np.arange(len(x))-c.a+24)/24)
            x[:,c.ids,:3,:3]=qslerp(np.broadcast_to(cf['open_shape'],(len(x),*cf['shape'].shape)),cf['shape'],close[:,None,None,None])
            if hasattr(c,'thumb_model'):
                from native_hand_motion import interpolate_shapes
                x[:,c.ids,:3,:3]=interpolate_shapes(rest[c.ids,:3,:3],cf['open_shape'],cf['shape'],close,c.s)
        x=x.astype(c.z['local'].dtype);g=fk(x,parents,c.z['world_transform'])
        q,bad=limits(x,g,c.s,policy);_,legacy_bad=limits(x,g,c.s);cross=hits_all(g,c.sk)
        palm_cross=palm_hits(g,c.sk)
        thumb_detail=NativeThumb(c).measure(tr(rest[c.ids[0],:3,:3])@x[:,c.ids[0],:3,:3])
        d=c.field.query(whole_skin(g[frames],c.sk),frames)*1000
        torso={s:float(max(0,-clearance(cloud(g,s,2),g[:,names.index('Spine02')]).min())*1000) for s in 'LR'}
        report=dict(seed=seed,candidate=int(ix),status='not_accepted',bad_frames=int(bad.sum()),cross_frames=np.flatnonzero(cross).tolist(),
                    legacy_bad_frames=int(legacy_bad.sum()),candidate_joint_policy=policy,
                    native_palm_cross_frames=np.flatnonzero(palm_cross).tolist(),
                    thumb_off_hinge_frames=np.flatnonzero((thumb_detail['off_hinge_deg']>.25).any(1)).tolist(),
                    contact_fraction=float(np.all([abs(d[:,pad]).min(1)<3 for pad in c.pads[:len(cf['targets'])]],axis=0).mean()),
                    hand_depth_max_mm=float(-d.min()),torso_max_mm=torso,elbow=q['肘横移'],motion=motion(g,x)[c.s],
                    peak_joint_step_deg=max(peakrot(x[:,j,:3,:3]) for j in [*jids(c.s),*c.ids.ravel()]),
                    body_translation_span=np.ptp(x[:,0,:3,3],axis=0).tolist(),
                    source_sha256=hashlib.sha256((c.p/'worker.npz').read_bytes()).hexdigest())
        name=Path(seed).stem+'-gpu-motion-'+str(ix)
        np.savez_compressed(out/(name+'.npz'),**dict(c.z,local=x))
        (out/(name+'.json')).write_text(json.dumps(report));print(report,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
