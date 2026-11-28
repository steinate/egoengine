"""Fit an open, support-clear thumb/index aperture around the same shaft section."""
from precision_contact import *


def fit(c, grip):
    seed=grip['parameters'].copy(); M=grip['M'];normal=grip['normals']
    v=c.shape(seed)[0]@M[:3,:3].T+M[:3,3]*1000
    ids=[p[np.argsort(np.linalg.norm(v[p]-t,axis=1))[:7]] for p,t in zip(c.pads[:len(grip['targets'])],grip['targets'])]
    target=[v[p]+n*9 for p,n in zip(ids,normal)]
    up=c.O[c.a,:3,:3].T@np.array([0.,0.,1.])
    F=c.field;inside=np.argwhere(F.d<0)/F.scale+F.lo;floor=(inside@up).min()*1000
    def pose(t):
        vertices,shape,B=c.shape(t);Q=mats(t[3:6])@M[:3,:3];P=M[:3,3]*1000+t[:3]
        return vertices@Q.T+P,shape,Q,P,B
    def loss(t):
        v,sh,Q,P,B=pose(t);terms=[]
        if os.getenv('A1_NATIVE_PALM_CLEARANCE')=='1':
            native=c.sk.points(B);hull=ConvexHull(native[c.palm_ids]).equations
            sd=(native[c.distal_skin]@hull[:,:3].T+hull[:,3]).max(1)
            terms.extend(np.minimum(np.sort(sd)[:40]-.8,0)*15)
        if os.getenv('A1_SEGMENT_CLEARANCE')=='1':
            from native_hand_self import opposing_segment_residual
            terms.extend(opposing_segment_residual(c.sk.points(B),c.sk,c.ids,all_digits=True)*25)
            _,_,mid=c.shape((t+seed)/2)
            terms.extend(opposing_segment_residual(c.sk.points(mid),c.sk,c.ids,all_digits=True)*25)
        for p,tar,n in zip(ids,target,normal):
            d=v[p]-tar;terms.extend((d@n)*1.3);terms.extend(d.mean(0)*.7)
        terms.extend(np.minimum(np.sort(c.sd(v))[:25]-3,0)*4)
        terms.extend(np.minimum(np.sort(v@up-floor)[:25]-.8,0)*4)
        for i in range(5):
            for j in range(i+1,5):
                d=cdist(v[c.sk.digit[i][::4]],v[c.sk.digit[j][::4]])
                terms.extend(np.minimum(np.sort(d.ravel())[:4]-2.5,0)*4)
        terms.extend(np.diff(t[15:27].reshape(4,3),axis=0).ravel()*.45)
        terms.extend((t[6:15]-seed[6:15])*.7);terms.extend((t[15:]-seed[15:])*.05)
        if hasattr(c,'thumb_model'):
            terms.extend((t[9:15]-c.thumb_model.project(t)[9:15])*30)
        terms.extend(t[:3]*.2);terms.extend(t[3:6]*10)
        return terms
    lo=np.r_[[-6]*3,[-.15]*3,[-1.3]*9,[0]*12,[-8]*4]
    hi=np.r_[[6]*3,[.15]*3,[1.3]*9,np.tile([64,80,59],4),[8]*4]
    start=seed.copy();start[:6]=0
    active_only=os.getenv('A1_OPEN_ACTIVE_ONLY')=='1'
    if active_only:
        # Preserve the already checked relaxed fingers. Opening a pinch does
        # not require all four long fingers to spread or curl independently.
        load_count=len(grip['targets'])-1
        active=np.r_[np.arange(15+3*load_count),np.arange(27,27+load_count)]
        def expand(p):
            t=start.copy();t[active]=p;return t
        r=least_squares(lambda p:loss(expand(p)),np.clip(start[active],lo[active]+.0001,hi[active]-.0001),bounds=(lo[active],hi[active]),max_nfev=120,diff_step=.0007,x_scale='jac')
        r.x=expand(r.x)
    else:
        r=least_squares(loss,np.clip(start,lo+.0001,hi-.0001),bounds=(lo,hi),max_nfev=100,diff_step=.0007,x_scale='jac')
    if hasattr(c,'thumb_model'):r.x=c.thumb_model.project(r.x)
    v,sh,Q,P,B=pose(r.x);H=np.eye(4);H[:3,:3]=Q;H[:3,3]=P*.001
    frames=np.repeat(rest[None],41,axis=0)
    frames[:,c.ids,:3,:3]=qslerp(np.broadcast_to(sh,(41,*sh.shape)),grip['shape'],np.linspace(0,1,41)[:,None,None,None])
    if hasattr(c,'thumb_model'):
        from native_hand_motion import interpolate_shapes
        frames[:,c.ids,:3,:3]=interpolate_shapes(rest[c.ids,:3,:3],sh,grip['shape'],np.linspace(0,1,41),c.s)
    globals=fk(frames,parents,np.eye(4));cross=hits_all(globals,c.sk);palm=palm_hits(globals,c.sk)
    splay_delta=0.
    splay_reference_blend=0.
    if os.getenv('A1_OPEN_COHERENT_SPLAY')=='1' and (cross.any() or palm.any()):
        # Opening the index toward the other fingers can intersect their
        # proximal skin even with coherent flexion. Move the unused fingers
        # together by the smallest bounded splay offset, rather than assigning
        # unrelated poses or silently accepting a crossed opening phase.
        from native_hand_motion import interpolate_shapes
        first_unused=27+len(grip['targets'])-1
        # Preserve the noncontact fingers' already clear closed-pose spread
        # before trying a shared offset. A common offset alone cannot repair
        # a ring/little-finger pair whose relative spread changed on opening.
        for blend in [.25,.5,.75,1.]:
            t=r.x.copy()
            t[first_unused:31]=(1-blend)*t[first_unused:31]+blend*seed[first_unused:31]
            vv,ss,qq,pp,bb=pose(t)
            if c.sd(vv).min()<2 or (vv@up-floor).min()<.5:continue
            test=frames.copy()
            test[:,c.ids,:3,:3]=interpolate_shapes(rest[c.ids,:3,:3],ss,grip['shape'],np.linspace(0,1,41),c.s)
            gg=fk(test,parents,np.eye(4));cc=hits_all(gg,c.sk);pc=palm_hits(gg,c.sk)
            if cc.any() or pc.any():continue
            r.x=t;v=vv;sh=ss;H[:3,:3]=qq;H[:3,3]=pp*.001
            cross=cc;palm=pc;splay_reference_blend=float(blend);break
        for magnitude in np.arange(.25,4.01,.25):
            if not (cross.any() or palm.any()):break
            found=False
            for delta in [-magnitude,magnitude]:
                t=r.x.copy();t[first_unused:31]+=delta
                if abs(t[27:31]).max()>8:continue
                vv,ss,qq,pp,bb=pose(t)
                if c.sd(vv).min()<2 or (vv@up-floor).min()<.5:continue
                test=frames.copy()
                test[:,c.ids,:3,:3]=interpolate_shapes(rest[c.ids,:3,:3],ss,grip['shape'],np.linspace(0,1,41),c.s)
                gg=fk(test,parents,np.eye(4));cc=hits_all(gg,c.sk);pc=palm_hits(gg,c.sk)
                if cc.any() or pc.any():continue
                r.x=t;v=vv;sh=ss;H[:3,:3]=qq;H[:3,3]=pp*.001
                cross=cc;palm=pc;splay_delta=float(delta);found=True;break
            if found:break
    return dict(open_M=H,open_shape=sh,open_parameters=r.x,open_cross_frames=np.flatnonzero(cross),open_palm_cross_frames=np.flatnonzero(palm),open_object_clearance_mm=float(c.sd(v).min()),open_support_clearance_mm=float((v@up-floor).min()),open_noncontact_splay_delta_deg=splay_delta,open_noncontact_splay_reference_blend=splay_reference_blend)


if __name__=='__main__':
    from candidate_event import resolve_event
    key=sys.argv[1];o=dest/'affordance-review'/key
    for path in sorted(o.glob(os.getenv('PRECISION_SEED_PATTERN','event-*-pinch-stance?.npz'))):
        c=Precision(key,resolve_event(key,path.relative_to(o)))
        grip=dict(np.load(path))
        if grip['cross'] or grip.get('palm_cross',0) or grip['depth']>4:continue
        from candidate_provenance import source_snapshot
        import shutil
        source_sha=hashlib.sha256(path.read_bytes()).hexdigest()
        archive=dest/'affordance-review/source-snapshots/grasp-inputs';archive.mkdir(exist_ok=True,parents=True)
        saved=archive/(source_sha+'.npz')
        if not saved.exists():shutil.copy2(path,saved)
        fitted=fit(c,grip)
        snapshot,snapshot_sha=source_snapshot(dest/'affordance-review')
        fitted['open_recipe_json']=json.dumps(dict(input_grip=str(saved),input_sha256=source_sha,
            source_snapshot=snapshot,source_snapshot_sha256=snapshot_sha,
            segment_clearance=os.getenv('A1_SEGMENT_CLEARANCE')=='1',
            palm_clearance=os.getenv('A1_NATIVE_PALM_CLEARANCE')=='1',
            native_thumb_hinges=hasattr(c,'thumb_model'),closure_samples=41,
            opening_active_digits_only=os.getenv('A1_OPEN_ACTIVE_ONLY')=='1',
            coherent_noncontact_splay=os.getenv('A1_OPEN_COHERENT_SPLAY')=='1',
            status='aperture_candidate_not_task_acceptance'))
        np.savez_compressed(path,**dict(grip,**fitted))
        print(path.name,{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in fitted.items() if k.endswith('_mm') or k=='open_cross_frames'},flush=True)
