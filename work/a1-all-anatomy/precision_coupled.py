"""Experimental native arm/finger contact solve at a fixed standing placement.

Unlike rigid wrist retargeting, the variables are wrist orientation, bounded
arm angles and native finger angles together. The wrist translation follows
the actual arm FK; it cannot be corrected by translating the torso per frame.
Contact patch residuals follow ContactOpt's geometric contact principle. This
is not the released learned ContactOpt network or a physical success claim.
"""
from precision_motion import *
from precision_open import fit as fit_aperture
from scipy.interpolate import PchipInterpolator


def solve(key, filename):
    from candidate_event import resolve_event
    c=PinchMotion(key,resolve_event(key,filename));out=dest/'affordance-review'/key;cf=dict(np.load(out/filename))
    u,e,w=jids(c.s);side=1 if c.s=='R' else -1;W=c.z['world_transform']
    g0=fk(c.z['local'][:1],parents,W)[0]
    lateral=c.lateral_axis;forward=unit(np.cross([0.,0.,1.],lateral))
    desired=(c.O@cf['M'])[c.a:c.b,:3,3];S=g0[u,:3,3].copy()
    S+=lateral*(np.median(desired@lateral)+side*.025-S@lateral)
    S+=forward*(np.min(desired@forward)-.26-S@forward)
    # A single placement for the whole episode, with original standing height.
    x=c.seed_pose(dict(cf,stance_reference=S));G=fk(x,parents,W)
    object_vertices=np.argwhere(c.field.d<0)/c.field.scale+c.field.lo
    floor=float((object_vertices@c.O[c.a,:3,:3].T+c.O[c.a,:3,3])[:,2].min())
    target=cf['targets'][:2];normals=cf['normals'][:2]
    seed=cf['parameters'].copy();seed[:6]=0
    lo=np.r_[[-2.4]*3,[-1.3]*9,[1]*12,[-8]*4,[32,-48,-28,-14]]
    hi=np.r_[[2.4]*3,[1.3]*9,np.tile([64,80,59],4),[8]*4,[126,48,28,14]]

    def pose(y,frame):
        t=np.r_[[0.,0.,0.],y[:28]];v,sh,B=c.shape(t)
        Q=mats(t[3:6])@cf['M'][:3,:3];H=c.O[frame,:3,:3]@Q
        bend,roll,flex,dev=np.deg2rad(y[-4:])
        el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(unit(rest[w,:3,3]),roll)
        wr=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
        U=H@wr.T@el.T;E=S+U@rest[e,:3,3];P=E+U@el@rest[w,:3,3]
        p_object=(P-c.O[frame,:3,3])@c.O[frame,:3,:3]*1000
        local=v@Q.T+p_object
        return local,sh,B,U,el,wr,P,E,t,Q

    def residual(y,frame,previous):
        v,sh,B,U,el,wr,P,E,t,Q=pose(y,frame);err=[]
        for ids,p,n in zip(c.pads[:2],target,normals):
            delta=v[ids]-p;keep=np.argsort((delta**2).sum(1))[:7];d=delta[keep]
            err.extend((d@n-.2)*2.5)
            err.extend((d.mean(0)-n*(d.mean(0)@n))*1.3)
        sd=c.sd(v);err.extend(np.minimum(np.sort(sd)[:30]+1.0,0)*5)
        world=v*.001@c.O[frame,:3,:3].T+c.O[frame,:3,3]
        err.extend(np.minimum(np.sort(world[:,2]-floor)[:25]-.0006,0)*5000)
        for i in range(5):
            for j in range(i+1,5):
                distance=cdist(v[c.sk.digit[i][::4]],v[c.sk.digit[j][::4]])
                err.extend(np.minimum(np.sort(distance.ravel())[:4]-3.,0)*5)
        flex=t[15:27].reshape(4,3)
        err.extend(np.diff(flex,axis=0).ravel()*.4)
        err.extend(np.maximum(abs(np.diff(flex,axis=0))-12,0).ravel())
        err.extend(t[27:]*.2);err.extend((t[6:15]-seed[6:15])*.4)
        # Conservative torso clearance for elbow/forearm segments. Full native
        # skin versus torso and scene checks are separate release requirements.
        C=S-side*.185*lateral-[0,0,.20]
        samples=E[None]+np.linspace(0,1,7)[:,None]*(P-E)
        offset=samples-C
        scaled=np.stack([offset@lateral/.18,offset@forward/.14,offset[:,2]/.27],1)
        err.extend(np.minimum(np.linalg.norm(scaled,axis=1)-1.10,0)*80)
        err.extend([min(((E-S)@lateral)*side+.005,0)*350,
                    max(E[2]-S[2]+.04,0)*200])
        err.extend((y-previous)*np.r_[[3.]*3,[.4]*9,[.02]*12,[.08]*4,[.015]*4])
        return np.asarray(err)

    frames=np.unique(np.r_[np.arange(c.a,c.b,18),c.b-1]);values=[];reports=[]
    previous=np.r_[seed[3:],cf['arm_parameters'].reshape(3,4)[0]]
    for frame in frames:
        r=least_squares(residual,np.clip(previous,lo+.0001,hi-.0001),args=(frame,previous),
                        bounds=(lo,hi),max_nfev=85,diff_step=.0007,x_scale='jac',ftol=2e-5)
        previous=r.x;values.append(r.x)
        v,sh,B,*_=pose(r.x,frame);sd=c.sd(v)
        report=dict(frame=int(frame),cost=float(r.cost),cross=int(hits_all(B[None],c.sk)[0]),
                    depth_mm=float(-sd.min()),gap_mm=[float(abs(sd[p]).min()) for p in c.pads[:2]])
        reports.append(report);print(key,'knot',report,flush=True)
    params=PchipInterpolator(frames,np.asarray(values),axis=0)(np.arange(c.a,c.b))
    params=np.clip(params,lo,hi)
    for frame,y in zip(range(c.a,c.b),params):
        v,sh,B,U,el,wr,P,E,t,Q=pose(y,frame)
        x[frame,u,:3,:3]=G[frame,parents[u],:3,:3].T@U
        x[frame,e,:3,:3]=el;x[frame,w,:3,:3]=wr;x[frame,c.ids,:3,:3]=sh
    # Prepare a true open aperture for the first closed pose. Its trajectory is
    # still subject to table/body checks; interpolation is not collision proof.
    v,sh,B,U,el,wr,P,E,t,Q=pose(params[0],c.a);M=np.eye(4);M[:3,:3]=Q
    M[:3,3]=(P-c.O[c.a,:3,3])@c.O[c.a,:3,:3]
    aperture=fit_aperture(c,dict(cf,M=M,shape=sh,parameters=t))
    pre=np.arange(c.a);approach=ease((pre-max(0,c.a-140))/min(c.a,140))
    for j in [u,e,w]:
        x[:c.a,j,:3,:3]=sequence_slerp(np.broadcast_to(x[0,j,:3,:3],(c.a,3,3)),
                                     np.broadcast_to(x[c.a,j,:3,:3],(c.a,3,3)),approach[:,None])
        x[c.b:,j,:3,:3]=x[c.b-1,j,:3,:3]
    finger_close=ease((pre-c.a+24)/24)
    x[:c.a,c.ids,:3,:3]=qslerp(np.broadcast_to(aperture['open_shape'],(c.a,*sh.shape)),
                              sh,finger_close[:,None,None,None])
    x[c.b:,c.ids,:3,:3]=x[c.b-1,c.ids,:3,:3]
    x=x.astype(c.z['local'].dtype);g=fk(x,parents,W);q,bad=limits(x,g,c.s);cross=hits_all(g,c.sk)
    ff=np.arange(c.a,c.b);sd=c.field.query(whole_skin(g[ff],c.sk),ff)*1000
    report=dict(key=key,seed_file=filename,source_worker_sha256=hashlib.sha256((c.p/'worker.npz').read_bytes()).hexdigest(),
        seed_sha256=hashlib.sha256((out/filename).read_bytes()).hexdigest(),stance_shoulder_world_m=S.tolist(),
        knot_reports=reports,bad=int(bad.sum()),cross_frames=np.flatnonzero(cross).tolist(),
        max_hand_depth_mm=float(-sd.min()),elbow=q['肘横移'],motion=motion(g,x)[c.s],
        peak_joint_step_deg=max(peakrot(x[:,j,:3,:3]) for j in [*jids(c.s),*c.ids.ravel()]),
        contact_fraction=float(((abs(sd[:,c.pads[0]]).min(1)<3)&(abs(sd[:,c.pads[1]]).min(1)<3)).mean()),
        status='experimental_not_accepted')
    name=Path(filename).stem+'-coupled';np.savez_compressed(out/(name+'.npz'),**dict(c.z,local=x))
    np.savez_compressed(out/(name+'-solver.npz'),frames=frames,parameters=values,stance=S)
    (out/(name+'.json')).write_text(json.dumps(report,indent=2));print('RESULT',report,flush=True)


if __name__=='__main__':solve(*sys.argv[1:])
