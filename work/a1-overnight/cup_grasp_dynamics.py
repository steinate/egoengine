"""Fit the handle from outside the vessel, then screen finger poses on its measured collision mesh."""
from cup_table_fit import *
from finger_coordination import audit as finger_review,CUP_LIMITS
from handle_ik import fit_grip,ten,torch
from rollout_seed_selection import setup as physics_selection
from girdle_trajectory import project
from girdle_reach import protract
from carry_probe import build
from torch.nn.functional import grid_sample

PARENT = 'overnight_cups_clearance_1'
VERSION = 'overnight_cups_handle_load'

def exterior_field(tri):
    # Preserve the handle's real aperture while excluding entry into the drinking cavity.
    p=np.unique(tri.reshape(-1,3),axis=0)*1000
    lower=p.min(0)-18; span=p.max(0)+18-lower
    shape=np.ceil(span/.65).astype(int)+1
    grid=np.stack(np.meshgrid(*(np.linspace(v,v+w,n) for v,w,n in zip(lower,span,shape)),indexing='ij'),-1)
    tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
    sd=np.concatenate([tree.compute_signed_distance(tensor(q*.001),nsamples=3,nthreads=3).numpy()*1000 for q in np.array_split(grid.reshape(-1,3),32)]).reshape(tuple(shape))
    # The body is circular about a vertical axis and the loop extends along +X.
    center=np.array([.5*(p[:,0].min()+p[:,0].min()+np.ptp(p[:,2])),.5*(p[:,2].min()+p[:,2].max())])
    left=p[p[:,0]<center[0]]
    heights=grid[0,:,0,1]
    radius=np.array([np.percentile(np.linalg.norm(left[abs(left[:,1]-y)<.65][:,[0,2]]-center,axis=1),99) if np.any(abs(left[:,1]-y)<.65) else np.nan for y in heights])
    valid=np.isfinite(radius);radius=np.interp(heights,heights[valid],radius[valid])
    radial=np.linalg.norm(grid[...,[0,2]]-center,axis=-1)-radius[None,:,None]
    vessel=np.maximum(radial,np.maximum(p[:,1].min()-grid[...,1],grid[...,1]-p[:,1].max()))
    field=ten(np.minimum(vessel,sd).transpose(2,1,0).copy())[None,None];lo=ten(lower);sz=ten(span)
    def sample(x):
        return grid_sample(field,(2*(x-lo)/sz-1)[None,None],mode='bilinear',padding_mode='border',align_corners=True)[0,0,0]
    return sample

def lateral_patch(tri, patch_record, sign):
    from parts import surface_samples
    pts,norms=surface_samples(tri,155000)
    m=dict(patch_record);rad=m['radial'];up=m['up'];axis=unit(np.cross(rad,up))
    on=(pts@rad>=m['gate_r'])&(abs(pts@up-m['gate_z'])<m['half_z'])
    # Opposite sides of the actual bridge, with separate sites for the two supporting fingers.
    goals=[];normals=[]
    center=m['points'].mean(0)
    for lateral,height in [(sign,0),(-sign,.0039),(-sign,-.0039)]:
        use=on & ((norms@axis)*lateral>.68)
        if not use.any():raise ValueError('handle faces unavailable')
        aim=center+up*height+axis*lateral*.0045
        best=np.flatnonzero(use)[np.argmin(np.linalg.norm(pts[use]-aim,axis=1))]
        goals.append(pts[best]);normals.append(norms[best])
    m.update(points=np.array(goals),normals=np.array(normals))
    return m

def supported_patch(tri,m):
    from parts import surface_samples
    pts,n=surface_samples(tri,180000)
    rad=m['radial'];up=m['up'];side=unit(np.cross(rad,up));h=m['opening_radius_m']
    center=m['gate_r']*rad+m['gate_z']*up+np.median(m['points']@side)*side
    tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
    def cast(o,d):
        out=tree.cast_rays(tensor(np.r_[o,d][None]),nthreads=1)
        t=out['t_hit'].numpy()[0];assert np.isfinite(t)
        nn=out['primitive_normals'].numpy()[0];nn=nn*(np.sign(nn@(-d)) or 1.)
        return o+t*d,nn
    ix,ni=cast(center+.32*h*rad,up)
    th,nt=cast(ix+.04*up+.001*rad,-up)
    assert ni@up<-.3 and nt@up>.3 and .001<np.linalg.norm(ix-th)<.025
    # The middle pad counters the vessel's gravitational moment farther inboard, on the exterior.
    aim=center+rad*(-.009)+up*(-.010)+side*.009
    allow=(n@rad>.4)&(abs(pts@up-aim@up)<.007)&(pts@rad<m['gate_r']-.003)
    i=np.flatnonzero(allow)[np.argmin(np.linalg.norm(pts[allow]-aim,axis=1))]
    return dict(m,points=np.array([th,ix,pts[i]]),normals=np.array([nt,ni,n[i]]))
def closing_forces(model,side):
    # Four newtons total from native distal phalanges, rotated with the hand, with no object actuator.
    thumb=side+'_Thumb3';index=side+'_Index3';middle=side+'_Mid3'
    axis=.5*(model['after_pos_'+index]+model['after_pos_'+middle])-model['after_pos_'+thumb]
    axis=axis/np.maximum(.0001,np.linalg.norm(axis,axis=1,keepdims=True))
    return {'preload_'+thumb:axis*2, 'preload_'+index:-axis*1.25, 'preload_'+middle:-axis*.75}

def fit(lateral=0):
    version=VERSION if not lateral else VERSION+'_pinch'+str(lateral)

    src,z,_,eq,h=setup(v=PARENT);x=z['local'].copy();world=z['world_transform'];steps=np.arange(len(x));k=K
    ref=HERE/'cup_collision'/k;doc=read(ref/'geometry.json');assert sha(ref/'parts.npz')==doc['parts_sha']
    parts=dict(np.load(ref/'parts.npz'));tri,_=extract(k,0);distance=exterior_field(tri);events=[]
    dest=folder/version/k;dest.mkdir(exist_ok=True,parents=True)
    for j,e in enumerate(specs[k]['windows']):
        s=e['side'];a,b=e['begin'],e['end'];W=names.index(s+'_Hand');parent=fk(x,prior['parents'],world);rank,log=physics_selection(k,j,z,e,collision_parts=parts,finger_control=closing_forces if lateral else None)
        print('start handle',j,flush=True)
        save_rank=rank
        def retain(y,geom,i):
            cost,receipt=save_rank(y,geom,i)
            if geom[0]==0 and geom[1]<=1.2:
                np.savez_compressed(dest/(s+'-seed-'+str(i)+'.npz'),local=y)
            if lateral==3:
                coordination=finger_review(y,prior['rest'],names,s,a,b)
                receipt['finger_coordination']=coordination
                return (int(geom[0]!=0),int(coordination['failed_frames']>0),*cost),receipt
            return (int(geom[0]!=0),*cost),receipt
        contact_patch=supported_patch(tri,patch(k,j)) if lateral in (2,3) else lateral_patch(tri,patch(k,j),lateral) if lateral else None
        rec=fit_grip(k,j,e,x,z,parent,transport=True,pad_preload=True,force_balance=True,native_field=distance,table_floor=h,candidate_grade=retain,patch_override=contact_patch,finger_policy=CUP_LIMITS if lateral==3 else None)
        g=fk(x,prior['parents'],world);P=np.stack([skins[s].points(y)*.001 for y in g]);over=depth(P,eq,h).max(1)
        lift=np.maximum(0,over+.002);lift[a:b]=0;lift=np.maximum(lift,gaussian_filter1d(maximum_filter1d(lift,13),2.4))*ease(np.maximum(a-steps,steps-b+1)/9)
        wrist=g[:,W].copy();wrist[:,2,3]+=lift
        g=protract(x,g,s,wrist,prior['parents'],names,fk,world);realize(x,g,s,wrist);g=fk(x,prior['parents'],world)
        shoulder=project(x,g,world,s,natural=True,polish=True,steps=300)
        g=fk(x,prior['parents'],world);P=np.stack([skins[s].points(y)*.001 for y in g]);clear=-1000*depth(P,eq,h).max(1)
        events.append(dict(recipe=rec,candidates=log,side=s,clearance_mm=clear.tolist(),shoulder=shoulder,finger_coordination=finger_review(x,prior['rest'],names,s,a,b)))
        (dest/('search-'+s+'.json')).write_text(json.dumps(events[-1]));print('side',s,rec['selection'],clear.min(),flush=True)
    np.savez_compressed(dest/'worker.npz',**dict(z,local=x))
    cfg=dict(parent=PARENT,parent_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(__file__),handle_solver=sha(HERE/'handle_ik.py'),cup=doc,events=events)
    (dest/'config.json').write_text(json.dumps(cfg));evaluate(k,version);assess((version,k));audit_part((k,version));run_one((k,version));q=summarize(k,version);build(k,version)
    print('postcheck',q['geometry_reasons'],flush=True)
    if not q['geometry_reasons']:render(k,version)
