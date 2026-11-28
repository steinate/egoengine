"""Experimental fixed-stance reach with contact-preserving shaft azimuth freedom.

The material axis and section come from the episode mesh. No frame-specific
world offsets or object trajectories are changed. Rotation about the shaft is
only a candidate: native surface/contact validation must still accept it.
"""
from precision_motion import *
from scipy.sparse import lil_matrix


def solve(c, grip):
    # Keep the original standing height instead of inheriting a hand optimizer's
    # compensating shoulder placement. One bounded static placement is allowed.
    original=fk(c.z['local'][:1],parents,c.z['world_transform'])[0]
    grip=dict(grip,stance_reference=original[jids(c.s)[0],:3,3])
    x=c.seed_pose(grip); W=c.z['world_transform']; G=fk(x,parents,W)
    xyz,ori,blend,shape=c.approach_path(x,G,grip)
    u,e,w=jids(c.s); cl=parents[u]; f=np.arange(c.a,c.b)
    xyz,ori,blend=xyz[f],ori[f],blend[f];S=G[f,u,:3,3]
    N=len(f); side=1 if c.s=='R' else -1
    object_pose=c.O[f.clip(0,c.b-1)]
    axis=mv(object_pose[:,:3,:3],grip['object_axis'])
    pivot=mv(object_pose[:,:3,:3],grip['section'])+object_pose[:,:3,3]
    def apply(p):
        bend,roll,flex,dev,azimuth=np.deg2rad(p.T)
        el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(unit(rest[w,:3,3]),roll)
        wr=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
        R=mats(axis*(azimuth*blend)[:,None]); H=R@ori
        P=pivot+mv(R,xyz-pivot)
        U=H@tr(wr)@tr(el); E=P-mv(U@el,rest[w,:3,3]); Sh=E-mv(U,rest[e,:3,3])
        return U,el,wr,E,Sh,P,H
    pref=np.repeat([[80.,0.,0.,0.,0.]],N,0)
    if 'arm_parameters' in grip:
        knots=[c.a,(c.a+c.b)//2,c.b-1]; vals=grip['arm_parameters'].reshape(3,4)
        pref[:,:4]=np.stack([np.interp(f,knots,vals[:,j]) for j in range(4)],1)
    pref[:,:4]=[40.,0,0,0]+(pref[:,:4]-[40.,0,0,0])*blend[:,None]
    def residual(t):
        p=t[:-3].reshape(N,5); offset=t[-3:]; U,el,wr,E,Sh,_,_=apply(p)
        out=((E-S-offset)@c.lateral_axis)*side
        # The active hand should remain on its own side of the chest midline.
        _,_,_,_,_,P,_=apply(p)
        own_side=((P-S-offset)@c.lateral_axis)*side
        point=np.c_[(Sh-S-offset)*4000,np.minimum(out+.005,0)*300,
                    np.maximum(E[:,2]-S[:,2]+.04,0)*180,
                    (p-pref)*[.006,.006,.008,.008,.004],
                    np.minimum(own_side+.14,0)*1200]
        dE=np.diff(E,axis=0);dU=np.diff(U,axis=0)
        temporal=np.c_[dE*60,np.maximum(np.linalg.norm(dE,axis=1)-.0065,0)*1000,
                       dU.reshape(-1,9)*25,
                       np.maximum(np.linalg.norm(dU,axis=(1,2))-np.sqrt(2)*np.deg2rad(4.5),0)*60]
        return np.r_[point.ravel(),(np.diff(p,axis=0)*.12).ravel(),
                     (np.diff(p,n=2,axis=0)*.8).ravel(),temporal.ravel(),offset*30]
    npoint=11*N; ndiff=5*(N-1)
    temporal_start=npoint+ndiff+5*(N-2)
    pattern=lil_matrix((temporal_start+14*(N-1)+3,5*N+3),dtype=int)
    for i in range(N):pattern[11*i:11*(i+1),5*i:5*(i+1)]=1
    for i in range(N-1):pattern[npoint+5*i:npoint+5*(i+1),5*i:5*(i+2)]=1
    for i in range(N-2):pattern[npoint+ndiff+5*i:npoint+ndiff+5*(i+1),5*i:5*(i+3)]=1
    for i in range(N-1):pattern[temporal_start+14*i:temporal_start+14*(i+1),5*i:5*(i+2)]=1
    for i in range(N):
        pattern[11*i:11*i+4,-3:]=1
        pattern[11*i+10,-3:]=1
    pattern[-3:,-3:]=1
    lo=np.r_[np.tile([32,-48,-28,-14,-170],N),[-.12,-.12,0]]
    hi=np.r_[np.tile([126,48,28,14,170],N),[.12,.12,.08]]
    initial_azimuth=float(os.getenv('PRECISION_REACH_AZIMUTH_DEG','0'))
    startp=pref.copy();startp[:,4]=initial_azimuth
    start=np.r_[startp.ravel(),[0,0,.001]]
    r=least_squares(residual,np.clip(start,lo+.00001,hi-.00001),bounds=(lo,hi),
                    jac_sparsity=pattern.tocsr(),max_nfev=220,x_scale='jac',ftol=1e-5)
    p=r.x[:-3].reshape(N,5); U,el,wr,E,Sh,P,H=apply(p)
    x[:,0,:3,3]+=r.x[-3:]@W[:3,:3]
    for j,q in [(u,tr(G[f,cl,:3,:3])@U),(e,el),(w,wr)]:
        idle=x[0,j,:3,:3].copy();x[f,j,:3,:3]=q
        pre=np.arange(c.a);amount=ease((pre-max(0,c.a-140))/min(c.a,140))
        x[:c.a,j,:3,:3]=sequence_slerp(np.broadcast_to(idle,(c.a,3,3)),np.broadcast_to(q[0],(c.a,3,3)),amount[:,None])
        x[c.b:,j,:3,:3]=q[-1]
    x[:,c.ids,:3,:3]=shape
    actual=fk(x,parents,W)
    return x,dict(optimizer_success=bool(r.success),nfev=r.nfev,
                  wrist_target_error_mm=(np.linalg.norm(actual[f,w,:3,3]-P,axis=1)*1000).tolist(),
                  static_stance_offset_m=r.x[-3:].tolist(),
                  initial_azimuth_deg=initial_azimuth,
                  azimuth_deg=p[:,4].tolist(),body_translation='constant for full episode')


def run(key,seed):
    from candidate_event import resolve_event
    c=PinchMotion(key,resolve_event(key,seed));out=dest/'affordance-review'/key;grip=dict(np.load(out/seed))
    x,report=solve(c,grip);x=x.astype(c.z['local'].dtype);g=fk(x,parents,c.z['world_transform'])
    q,bad=limits(x,g,c.s);cross=hits_all(g,c.sk);ff=np.arange(c.a,c.b)
    d=c.field.query(whole_skin(g[ff],c.sk),ff)*1000
    contact=(abs(d[:,c.pads[0]]).min(1)<3)&(abs(d[:,c.pads[1]]).min(1)<3)
    report.update(seed=seed,source_sha256=hashlib.sha256((c.p/'worker.npz').read_bytes()).hexdigest(),
        bad=int(bad.sum()),cross_frames=np.flatnonzero(cross).tolist(),
        contact_fraction=float(contact.mean()),hand_depth_max_mm=float(-d.min()),
        elbow=q['肘横移'],motion=motion(g,x)[c.s],
        peak_joint_step_deg=max(peakrot(x[:,j,:3,:3]) for j in [*jids(c.s),*c.ids.ravel()]),
        status='diagnostic_only_requires_full_validation')
    name=Path(seed).stem+'-fixed-reach-ownside-'+str(int(report['initial_azimuth_deg']));np.savez_compressed(out/(name+'.npz'),**dict(c.z,local=x))
    (out/(name+'.json')).write_text(json.dumps(report))
    print(name,{k:v for k,v in report.items() if k not in ('wrist_target_error_mm','azimuth_deg')},
          'wrist_max_mm',max(report['wrist_target_error_mm']),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
