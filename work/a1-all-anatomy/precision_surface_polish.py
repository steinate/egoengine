"""Refine a natural reach candidate using contact patches, not fixed pad points.

The shaft contact region may slide axially within 12 mm of its selected
section. Original target errors are still reported, not hidden. Surface gap,
normal opposition, full-skin collision and subsequent physical trials decide
whether this is useful. No episode trajectories or published files are edited.
"""
from precision_contact import *
from native_hand_self import opposing_segment_residual
from candidate_provenance import source_snapshot,file_receipt
from candidate_event import resolve_event


def run(key,filename):
    os.environ['A1_NATIVE_THUMB_HINGES']='1'
    c=Precision(key,resolve_event(key,filename));root=dest/'affordance-review'/key;path=root/filename
    cf=dict(np.load(path));seed=cf['parameters'].copy();seed[:6]=0
    axis=unit(cf['object_axis']);targets=cf['targets'][:2];normals=cf['normals'][:2]
    up=c.O[c.a,:3,:3].T@np.array([0.,0.,1.])
    cloud=np.argwhere(c.field.d<0)/c.field.scale+c.field.lo
    floor=(cloud@up).min()*1000
    opposition=float(os.getenv('A1_PATCH_NORMAL_OPPOSITION','.8'))
    opposition_weight=float(os.getenv('A1_PATCH_NORMAL_WEIGHT','20'))
    shaft_only=os.getenv('A1_SHAFT_SURFACE_ONLY')=='1'
    def pose(t):
        native,shape,B=c.shape(t);M=cf['M'].copy()
        M[:3,:3]=mats(t[3:6])@M[:3,:3];M[:3,3]+=t[:3]*.001
        return native@M[:3,:3].T+M[:3,3]*1000,shape,B,M
    def residual(t):
        v,shape,B,M=pose(t);sd=c.sd(v);terms=[];normal=[];centers=[]
        for pad,target,desired_normal in zip(c.pads[:2],targets,normals):
            selected=pad[np.argsort(abs(sd[pad]))[:7]]
            points=v[selected];delta=points.mean(0)-target
            centers.append(points.mean(0))
            terms.extend((sd[selected]-.25)*9)
            axial=delta@axis;transverse=delta-axial*axis
            terms.extend(transverse*.7)
            terms.append(max(0,abs(axial)-12)*3)
            gradient=np.stack([(c.sd(points+.4*a)-c.sd(points-.4*a))/.8 for a in np.eye(3)],1)
            n=unit(unit(gradient).mean(0));normal.append(n)
            terms.append(max(0,.7-n@desired_normal)*10)
            if shaft_only:terms.append(max(0,abs(n@axis)-.12)*80)
        terms.append(max(0,normal[0]@normal[1]+opposition)*opposition_weight)
        if shaft_only:terms.append(max(0,abs((centers[0]-centers[1])@axis)-2)*6)
        terms.extend(np.minimum(np.sort(sd)[:40]+.8,0)*18)
        terms.extend(np.minimum(np.sort(v@up-floor)[:20]-.5,0)*8)
        native=c.sk.points(B);hull=ConvexHull(native[c.palm_ids]).equations
        palm=(native[c.distal_skin]@hull[:,:3].T+hull[:,3]).max(1)
        terms.extend(np.minimum(np.sort(palm)[:40]-.7,0)*15)
        terms.extend(opposing_segment_residual(native,c.sk,c.ids,all_digits=True)*25)
        flex=t[15:27].reshape(4,3)
        terms.extend(np.diff(flex,axis=0).ravel()*.35)
        terms.extend(np.maximum(abs(np.diff(flex,axis=0))-12,0).ravel()*1.5)
        terms.extend((t[9:15]-c.thumb_model.project(t)[9:15])*30)
        terms.extend((t[6:15]-seed[6:15])*.7)
        terms.extend((t[15:]-seed[15:])*.04)
        terms.extend(t[:3]*.25);terms.extend(t[3:6]*12)
        return np.asarray(terms)
    lo=np.r_[[-4.]*3,[-.06]*3,[-1.3]*9,[0]*12,[-8]*4]
    hi=np.r_[[4.]*3,[.06]*3,[1.3]*9,np.tile([64,80,59],4),[8]*4]
    if shaft_only:
        lo[:6]=[-15]*3+[-.25]*3;hi[:6]=[15]*3+[.25]*3
    result=least_squares(residual,np.clip(seed,lo+1e-5,hi-1e-5),bounds=(lo,hi),
                         max_nfev=120,diff_step=.0005,x_scale='jac',ftol=1e-5)
    t=c.thumb_model.project(result.x);v,shape,B,M=pose(t)
    signed=c.sd(v);metrics=contact_patch_metrics(c,v,targets)
    selected_patch_centers=np.array([v[pad[np.argsort(abs(signed[pad]))[:7]]].mean(0) for pad in c.pads[:2]])
    snapshot,sha=source_snapshot(dest/'affordance-review')
    recipe=dict(method='native patch contact objective; retain both point errors and region displacement',
                source=file_receipt(path),source_snapshot=snapshot,source_snapshot_sha256=sha,
                shaft_region_half_width_mm=12,thumb_constraint=c.thumb_model.recipe(),
                target_normal_dot=-opposition,normal_weight=opposition_weight,
                shaft_sidewall_only=shaft_only,pad_axial_difference_limit_mm=2 if shaft_only else None,
                status='static_candidate_not_accepted')
    cf.update(M=M,shape=shape,parameters=t,depth=-signed.min(),cross=int(hits_all(B[None],c.sk)[0]),
              palm_cross=int(palm_hits(B[None],c.sk)[0]),cost=result.cost,**metrics,
              affordance_region_targets=targets,targets=selected_patch_centers,
              normals=metrics['measured_contact_normals'],
              area=np.array([c.area[pad][abs(signed[pad])<2.5].sum() for pad in c.pads]),
              recipe_json=json.dumps(recipe))
    output=path.with_name(path.stem+'-surface'+os.getenv('A1_PATCH_LABEL','')+'.npz');np.savez_compressed(output,**cf)
    print(output,dict(depth=float(cf['depth']),cross=int(cf['cross']),palm=int(cf['palm_cross']),
          normal_dot=float(cf['measured_normal_dot']),target_error=cf['measured_target_error_mm'].tolist()),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
