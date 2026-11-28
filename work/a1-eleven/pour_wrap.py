"""Fit separated Worker digits to the exterior of a CAD handle or vessel neck."""
from itertools import combinations
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from fit_surface import *
from audit import DIGITS, hits

def rotation(v):
    return Rotation.from_rotvec(v).as_matrix()

def ramp(t):
    t=np.clip(t,0,1)
    return t**3*(10-15*t+6*t*t)

def section_model(key,tri,T,onset):
    directory=run/'a1-pour-grip'/key/'feature.npz'
    if directory.exists():
        with np.load(directory) as f:
            return {k:f[k] for k in ('dirs','profile','centers','z','z0','z1')}
    if 'redwine' not in key:
        raise ValueError(f'Missing measured feature for {key}')
    xyz=tri@T[onset,:3,:3].T+T[onset,:3,3]
    low,high=xyz[:,:,2].min(),xyz[:,:,2].max()
    # Bound the narrow, load-bearing section above the bulb and below the flared lip.
    z=low+(high-low)*np.linspace(.48,.78,65)
    angle=np.arange(80)*2*np.pi/80
    dirs=np.c_[np.cos(angle),np.sin(angle)]
    a=xyz.reshape(-1,3);b=np.roll(xyz,-1,axis=1).reshape(-1,3)
    centers=[];profiles=[]
    for level in z:
        use=(a[:,2]<level)!=(b[:,2]<level);v=a[use];delta=b[use]-v
        xy=v[:,:2]+delta[:,:2]*((level-v[:,2])/delta[:,2])[:,None]
        center=(xy.max(0)+xy.min(0))*.5
        centers.append(center);profiles.append(((xy-center)@dirs.T).max(0))
    return dict(z=z,z0=z[0],z1=z[-1],dirs=dirs,profile=np.array(profiles),centers=np.array(centers))

def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz'
    cfg=read(src.with_name('config.json'));data=dict(np.load(src));x=data['local'].copy()
    g=fk(x,prior['parents'],data['world_transform']);e,=cfg['interaction_windows']
    a,b=e['start'],e['end_exclusive'];side=e['side'];wrist=names.index(side+'_Hand')
    obj=run/'a1-hoi-quality'/k/'objects'/e['object'];fld=np.load(obj/'field.npz');tri=np.load(obj/'tri.npz')['tri'];T=fld['T']
    F=section_model(k,tri,T,a);O=T@np.linalg.inv(T[a]);inv=np.linalg.inv(O)
    opt=read(root/'options.json')
    sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side)
    joints=np.array([[names.index(side+'_'+d+str(i)) for i in (1,2,3)] for d in DIGITS]);parents=prior['parents']
    ids=np.unique(np.r_[np.arange(0,len(sk.coef),opt.get("stride",5)),np.concatenate([v[::4] for v in sk.tip])])
    coef=sk.coef[ids];pads=[np.flatnonzero(np.isin(ids,j)) for j in sk.tip]
    bone_by_vertex=sk.bones[sk.coeff[:,:,3].argmax(1)]
    patch=[np.flatnonzero(bone_by_vertex[ids]==u) for u in joints.ravel()]
    sep_a,sep_b=zip(*[(i,j) for i in range(15) for j in range(i+1,15) if i//3!=j//3])
    sep_a=np.array(sep_a);sep_b=np.array(sep_b)
    idx=np.arange(72)+.5; zz=1-2*idx/len(idx); az=idx*np.pi*(3-np.sqrt(5))
    directions=np.stack((np.sqrt(1-zz**2)*np.cos(az),np.sqrt(1-zz**2)*np.sin(az),zz),axis=0)
    all_digits=[np.flatnonzero(np.isin(ids,d)) for d in sk.digit]
    planes=list(combinations(range(5),2))
    def segment_clearance(p):
        proj=p@directions
        low=np.stack([proj[v].min(0) for v in patch])
        high=np.stack([proj[v].max(0) for v in patch])
        whole_low=np.stack([proj[v].min(0) for v in all_digits])
        whole_high=np.stack([proj[v].max(0) for v in all_digits])
        gaps=[max((whole_low[i]-whole_high[j]).max(),(whole_low[j]-whole_high[i]).max()) for i,j in planes]
        return np.r_[np.maximum(low[sep_a]-high[sep_b],low[sep_b]-high[sep_a]).max(1),gaps]
    A=F['dirs'];z=F['z']*1000;cc=F['centers']*1000;rr=F['profile']*1000
    z0,z1=np.array([F['z0'],F['z1']])*1000
    def section(p):
        level=np.clip(np.interp(p[:,2],z,np.arange(len(z))),0,len(z)-1.00001);i=level.astype(int);v=(level-i)[:,None]
        xy=p[:,:2]-(cc[i]+v*(cc[i+1]-cc[i]));offset=xy@A.T-rr[i]-v*(rr[i+1]-rr[i])
        return offset.max(1),xy
    def closest(p):
        wall,xy=section(p)
        gap=abs(wall)+np.maximum(z0-p[:,2],0)+np.maximum(p[:,2]-z1,0)
        ix=[t[np.argsort(gap[t])[:4]] for t in pads]
        return np.array([p[j].mean(0) for j in ix]),np.array([gap[j].mean() for j in ix])
    best=None
    f=(a+b)//2
    # Use the same exterior-handed approach as the published wrist. Positions are mm.
    baseline=inv[f]@g[f,wrist]
    # Select an initialization on the native skeleton; the optimizer uses
    # the original bone lengths and the recorded wrist as its reference.
    # Bone rotations in the reference rest pose provide a self-collision-free seed.
    finger_local=(prior['rest'][joints] if opt.get('seed','rest')=='rest' else x[0 if opt['seed']=='start' else f,joints]).astype(float)
    finger_local[:,:,:3,3]=x[f,joints,:3,3]
    hand_g=(inv[f]@g[f]).astype(float)
    def pose(q):
        gg=hand_g.copy()
        angles=q[6:].reshape(5,3)
        rv=np.zeros((5,3,3));rv[:,0,0]=angles[:,0];rv[:,0,2]=angles[:,1];rv[:,1,2]=angles[:,2];rv[:,2,2]=angles[:,2]*.65
        rv[0,0,1]=angles[0,0]*.6
        rot=finger_local[:,:,:3,:3]@rotation(np.deg2rad(rv.reshape(-1,3))).reshape(5,3,3,3)
        for l in range(3):
            local=finger_local[:,l].copy();local[:,:3,:3]=rot[:,l];gg[joints[:,l]]=gg[parents[joints[:,l]]]@local
        Q=rotation(np.deg2rad(q[3:6]));pivot=baseline[:3,3]*1000
        points=(coef@gg[sk.bones,:3,:].transpose(0,2,1).reshape(-1,3))*1000
        return (points-pivot)@Q.T+pivot+q[:3],gg,rot,Q
    p0,gg,_,_=pose(np.zeros(21));tips=np.array([p0[t].mean(0) for t in pads]);center=cc[len(cc)//2]
    phi=np.arctan2(*(tips[0,:2]-tips[1:,:2].mean(0))[::-1]);s=1 if side=='R' else -1
    # Signed order is anatomical: follow MCP ordering even for the mirrored hand.
    sign=1 if gg[joints[1,0],2,3]>=gg[joints[4,0],2,3] else -1
    axis_levels=.5+sign*np.array([.10,.34,.11,-.12,-.35])
    levels=z0+axis_levels*(z1-z0);reps=np.arange(5)
    field=fld['dist'].T.astype(float)*1000;lo=fld['lo'];scale=(np.array(field.shape)-1)/(fld['hi']-lo);back=np.linalg.inv(T[a])
    def distance(p):
        xyz=(p*.001)@back[:3,:3].T+back[:3,3];u=(xyz-lo)*scale;clip=np.clip(u,0,np.array(field.shape)-1)
        return map_coordinates(field,clip.T,order=1,prefilter=False)+np.linalg.norm((u-clip)/scale,axis=1)*1000
    # Surface-separation proxy for non-neighbouring phalanges. Native mesh intersections
    # are counted independently below, with the full mesh and no proxy radii.
    def phalanges(p,gg,Q):
        v=gg[joints,:3,3]*1000;pivot=baseline[:3,3]*1000
        v=(v-pivot)@Q.T+pivot
        tip=np.array([p[t].mean(0) for t in pads])
        return v,tip
    bounds=np.r_[[45.]*3,[42.]*3,np.tile([38.,105.,110.],5)]
    Ffile=run/'a1-pour-grip'/k/'feature.npz'
    if Ffile.exists():
        exterior=np.load(Ffile);field=exterior['grid'].T.astype(float)*1000
        lo=exterior['lo'];scale=(np.array(field.shape)-1)/(exterior['hi']-lo);back=np.eye(4)
    bounds[:3]=opt.get('wrist_mm',bounds[0])
    bounds[3:6]=opt.get('wrist_deg',bounds[3])
    for offset in opt.get('bearings',[0,-40,40]):
        angles=phi+np.deg2rad(offset+s*np.array([0,145,165,182,199]))
        uv=np.c_[np.cos(angles),np.sin(angles)];ii=np.searchsorted(z,levels).clip(0,len(z)-1)
        radius=np.min(rr[ii]/np.maximum(.0001,uv@A.T),axis=1)
        targets=np.c_[cc[ii]+(radius+.5)[:,None]*uv,levels]
        def residual(q):
            p,gg,rot,Q=pose(q);raw,xy=section(p);d=distance(p);blocks=[]
            for i,t in enumerate(pads):
                err=np.linalg.norm(p[t]-targets[i],axis=1);j=t[np.argsort(err)[:6]]
                blocks.extend([(.37*(p[j].mean(0)-targets[i])),2.5*np.sort(abs(raw[j]-opt.get('clearance',1.05)))[:4],1.1*np.sort(np.linalg.norm(p[j]-targets[i],axis=1))[:3]])
            blocks.append(10.*np.maximum(0,2.2-segment_clearance(p)))
            neck=(p[:,2]>=z0)&(p[:,2]<=z1)
            blocks.append(4.*np.sort(np.where(neck,np.minimum(raw-.25,0),0))[:16])
            blocks.extend([opt.get('skin_weight',5.)*np.minimum(0,np.sort(d)[:14]-opt.get('clearance',1.05)),.05*q[:6],.035*q[6:]])
            v,tip=phalanges(p,gg,Q);v+=q[:3];mid=(v[:,1:]+v[:,:-1])*.5
            finger=np.stack((mid[:,1],v[:,2],(v[:,2]+tip)*.5,tip),axis=1)
            # Each digit remains in its lane, with explicit spatial clearance even
            # when projection or depth order makes two fingers appear superposed.
            for i,j in combinations(range(5),2):
                blocks.append(1.9*np.maximum(0,(14 if 0 in (i,j) else 13)-cdist(finger[i],finger[j]).min(axis=1)))
            blocks.append(1.15*np.maximum(0,8-sign*(tip[1:-1,2]-tip[2:,2])))
            return np.concatenate(blocks)
        def jac(q):
            v=residual(q);return np.stack([(residual(q+t*.12)-v)/.12 for t in np.eye(len(q))],axis=1)
        q=np.zeros(21);q[:3]=np.clip(targets.mean(0)-tips.mean(0),-bounds[:3],bounds[:3])
        sol=least_squares(residual,q,jac=jac,bounds=(-bounds,bounds),max_nfev=85,ftol=.0005)
        pp,gg,rot,Q=pose(sol.x);full=(sk.points(gg)-baseline[:3,3]*1000)@Q.T+baseline[:3,3]*1000+sol.x[:3]
        crossings=sum(hits(full[sk.faces[i]],full[sk.faces[j]]) for i,j in combinations(range(5),2))
        val=sol.cost+crossings*3000+8.*max(0,1.-float(distance(full).min()))**2+20000*max(0,2-int(((closest(pp)[1][1:]<3.5)&(closest(pp)[1][0]<3.5)).sum()))
        if best is None or val<best[0]:best=val,sol.x,rot,Q,crossings,targets
    val,q,rot,Q,crossings,targets=best
    N=baseline.copy();N[:3,:3]=Q@N[:3,:3];N[:3,3]+=q[:3]*.001;world=O@N
    frames=np.arange(len(x));weight=ramp((frames-a+65)/61)*ramp((b+65-frames)/65)
    # Transport the correction on top of the original smooth wrist path. Clamp
    # its material orientation at both ends; some objects reset after release.
    W=g[:,wrist]
    local_delta=np.linalg.inv(baseline)@N
    world=W@local_delta
    ori=W[:,:3,:3]
    if opt.get('transport',True):
        # Use a relative correction at either endpoint to continue the original
        # approach/release path. Never differentiate a post-release scene reset.
        desired=O@N
        deltas=np.linalg.inv(W)@desired
        deltas[:a]=deltas[a];deltas[b:]=deltas[b-1]
        world=W@deltas
    relative=Rotation.from_matrix(ori.transpose(0,2,1)@world[:,:3,:3]).as_rotvec()
    reach(x,g,side,(world[:,:3,3]-W[:,:3,3])*weight[:,None],ori@rotation(relative*weight[:,None]))
    # Filter only the additional joint correction; retain the original motion.
    for bone in ('Upperarm','Forearm','Hand'):
        u=names.index(side+'_'+bone);orig=data['local'][:,u,:3,:3].copy()
        delta=Rotation.from_matrix(orig.transpose(0,2,1)@x[:,u,:3,:3]).as_rotvec()
        x[:,u,:3,:3]=orig@rotation(gaussian_filter1d(delta,opt.get('sigma',3),axis=0,mode='nearest'))
    for i,j in np.ndindex(5,3):
        u=joints[i,j];base=np.broadcast_to(prior['rest'][u,:3,:3],(len(x),3,3)).copy();v=Rotation.from_matrix(base.transpose(0,2,1)@rot[i,j]).as_rotvec()
        x[:,u,:3,:3]=base@rotation(v*weight[:,None])
    recipe=dict(algorithm='native exterior grasp with separated digits',feature=e['object'],interval=[a,b],wrist=N.tolist(),finger_change_degrees=q[6:].reshape(5,3).tolist(),target_pad_mm=targets.tolist(),reference_frame=f,static_digit_triangle_intersections=crossings)
    newg=fk(x,parents,data['world_transform']);results={}
    # Independently inspect against all native digit triangles at grasp, tilt and release samples.
    for label,H in [('before',g),('after',newg)]:
        stats=[]
        for t in np.unique(np.r_[a,b-1,np.linspace(a,b-1,19).astype(int)]):
            pts=sk.points(H[t]);p=pts@inv[t,:3,:3].T+inv[t,:3,3]*1000
            ct,gaps=closest(p[ids]);_,radial=section(ct);radial=unit(radial);opp=(radial[1:]@radial[0]<-.3)&(gaps[1:]<=3.5)&(gaps[0]<=3.5)
            cross=sum(hits(pts[sk.faces[i]],pts[sk.faces[j]]) for i,j in combinations(range(5),2))
            stats.append(dict(frame=int(t),self_hits=cross,opposing_digits=int(opp.sum()),gaps_mm=np.round(gaps,2).tolist()))
        results[label]=stats
    (root/(k+'.wrap.json')).write_text(json.dumps(results))
    print(k,'static hits',crossings,[(lab,sum(v['self_hits']>0 for v in stats),sum(v['opposing_digits']>=2 for v in stats)) for lab,stats in results.items()],flush=True)
    write_task(row,src,cfg,data,x,np.load(m['worker'])['local'],[recipe],dict(grip_weight=weight,material_wrist=N,finger_local_rotations=rot))
for key in jobs:solve(key)
