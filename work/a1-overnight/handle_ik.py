"""Fit registered Worker finger pads and the six-DoF wrist to an actual handle opening."""
from qualification import *
from material_grasp import material
sys.path[:0]=[str(folder),str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle')]
from templates import library
from lock import R,ease,realize,fingers
from review import objtree
from parts import patch,audit_part
from mesh_parts import extract
from fit_overnight import digitrot,torch,ten
from scipy.spatial.transform import Rotation
from itertools import combinations
V='overnight_patch'

def rigid_registration(source,destination):
    a=source.mean(0);b=destination.mean(0)
    u,_,v=np.linalg.svd((source-a).T@(destination-b))
    v[-1]*=np.linalg.det(v.T@u.T)
    Q=v.T@u.T
    return Q,b-Q@a

def fit_grip(k,j,e,x,z,g,solid=False,transport=False,hook=False,force_balance=False,housing=False,pad_preload=False,candidate_grade=None,patch_override=None,table_floor=None,contact_hulls=None,native_field=None,view_direction=None,body_envelope=False,finger_policy=None):
    s=e['side'][0].upper();sk=skins[s];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));f=(a+b)//2
    tri,T=extract(k,j)
    if patch_override is not None:m=patch_override
    elif solid:
        from solid_parts import support_part
        pp=sk.points(g[f]);pads=np.stack([pp[ix].mean(0)*.001 for ix in sk.tip]);pads=(pads-T[f,:3,3])@T[f,:3,:3]
        m=support_part(k,e.get('object',e.get('link')),plan[k]['events'][j],tri,unit(T[0,2,:3]),pads,force_balance=force_balance)
    else:m=patch(k,j)
    if hook:
        from hook_handle import upper_bridge
        m=upper_bridge(tri,m)
    digit_count=len(m['digits'])
    tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
    wr=names.index(s+'_Hand');W=g[:,wr];jn=np.array([[names.index(s+'_'+digit+str(l)) for l in (1,2,3)] for digit in DIGITS])
    js=jn.ravel();P0=sk.points(g[f]);loc0=(P0-W[f,:3,3]*1000)@W[f,:3,:3]
    choices=[(k,loc0,x[f,js,:3,:3]),*library(s)]
    seeds=[];labels=[];targets=[];normals=[];rots=[];trans=[];sc=1 if s=='R' else -1
    for name,cloud,rot in choices:
        source=np.stack([cloud[ids].mean(0) for ids in sk.tip[:digit_count]])
        for sign in (1,-1):
            nr=m['normals'].copy();tgt=m['points'].copy()*1000
            if sign<0:
                # Mirror the ordered targets along the axis, keeping them on real inner/outer surfaces.
                tgt[[1,2]]=tgt[[2,1]];nr[[1,2]]=nr[[2,1]]
            for approach in ((1,) if (solid or hook or 'radial' not in m) else (1,-1)):
                if approach<0 and not solid:
                    # Put the thumb inside and the two finger pads outside when compatible with arm reach.
                    axis=m['radial'];delta=((tgt[0]-.5*(tgt[1]+tgt[2]))@axis)
                    tgt[0]-=axis*delta;tgt[1:]+=axis*delta;nr=-nr
                    hit=tree.compute_closest_points(tensor(tgt*.001),nthreads=1);tgt=hit['points'].numpy()*1000
                Q,t=rigid_registration(source,tgt+2.3*nr)
                seeds.append(rot);rots.append(Q);trans.append(t);targets.append(tgt);normals.append(nr);labels.append((name,int(sign),int(approach)))
    B=len(seeds);bone={n:i for i,n in enumerate(sk.bones)};order=[[bone[d] for d in line] for line in jn]
    rest=prior['rest'][js,:3,:3];relative=rest.transpose(0,2,1)@np.stack(seeds)
    def ang(i,seq):return Rotation.from_matrix(relative[:,i]).as_euler(seq)
    params=[*(ang(0,'XYZ')*[1,sc,sc]).T,sc*ang(1,'ZYX')[:,0],sc*ang(2,'ZYX')[:,0]]
    for h in [3,6,9,12]:params.extend([ang(h,'XYZ')[:,0],ang(h,'XYZ')[:,2]*sc,ang(h+1,'ZYX')[:,0]*sc,ang(h+2,'ZYX')[:,0]*sc])
    lo=ten(np.deg2rad([-54,-68,-54,-2,-2]+[-19,-3,-2,-2]*4));hi=ten(np.deg2rad([54,68,81,99,81]+[19,93,99,81]*4));q0=ten(np.stack(params,1)).clamp(lo,hi);q=q0.detach().clone().requires_grad_()
    rv=torch.zeros(B,3,device='cuda',requires_grad=True);shift=torch.zeros_like(rv).requires_grad_();Q0=ten(rots);t0=ten(trans)
    nr=ten(normals);goal=ten(targets);restR=ten(rest);trs=ten(x[f,js,:3,3]*1000);base=np.linalg.inv(W[f])@g[f,sk.bones];ids=np.unique(np.r_[np.arange(len(sk.coef))[::4],np.concatenate([i[::2] for i in sk.tip])])
    if contact_hulls is not None or native_field is not None:ids=np.unique(np.r_[np.arange(len(sk.coef))[::2],np.concatenate(sk.tip)])
    offsets=ten(sk.coeff[ids,:,:3]*1000);coeff=ten(sk.coeff[ids,:,3]);pads=[np.flatnonzero(np.isin(ids,ix)) for ix in sk.tip];dg=[np.flatnonzero(np.isin(ids,ix)) for ix in sk.digit]
    I=torch.eye(3,device='cuda');planes=ten(unit(np.concatenate([np.eye(3),np.random.default_rng(915).normal(size=(49,3))]))).T
    def pose():
        RR=restR@digitrot(q,sc);rot=ten(base[:,:3,:3]).expand(B,-1,-1,-1).clone();pos=ten(base[:,:3,3]*1000).expand(B,-1,-1).clone()
        for l in range(3):
            ix=np.arange(5)*3+l;bi=[o[l] for o in order]
            P=I if l==0 else rot[:,[o[l-1] for o in order]]
            Y=0 if l==0 else pos[:,[o[l-1] for o in order]]
            rot[:,bi]=P@RR[:,ix];pos[:,bi]=Y+(P@trs[ix,:,None]).squeeze(-1)
        local=torch.einsum('fbij,vbj->fvi',rot,offsets)+torch.einsum('fbi,vb->fvi',pos,coeff)
        skew=rv[:,:,None]*I
        a0,b0,c0=rv.unbind(-1);o=a0*0;K=torch.stack([o,-c0,b0,c0,o,-a0,-b0,a0,o],1).reshape(-1,3,3);n=rv.norm(dim=-1)[:,None,None]
        Q=(I+torch.sinc(n/np.pi)*K+.5*torch.sinc(n/(2*np.pi)).square()*(K@K))@Q0;t=t0+shift*18
        return local@Q.transpose(1,2)+t[:,None],Q,t,RR,local
    sample=np.unique(np.linspace(a,b-1,min(30,b-a)).astype(int));sh,el,w=[g[sample,names.index(s+'_'+n),:3,3]*1000 for n in ('Upperarm','Forearm','Hand')]
    shoulder=ten(np.einsum('fi,fij->fj',sh-T[sample,:3,3]*1000,T[sample,:3,:3]));span=ten(np.linalg.norm(sh-el,axis=1)+np.linalg.norm(w-el,axis=1));origW=ten(np.einsum('fi,fij->fj',w-T[sample,:3,3]*1000,T[sample,:3,:3]))
    pairs=list(combinations(range(5),2));ia,ib=np.array(pairs).T;opt=torch.optim.Adam([q,shift,rv],lr=.025)
    if force_balance:
        # Each sampled gravity direction has a free set of compressive forces on the real pad sites.
        dirs=np.unique(np.round(T[np.unique(np.linspace(a,b-1,5,dtype=int)),2,:3],3),axis=0)
        grav=ten(dirs);com=ten((tri.reshape(-1,3).max(0)+tri.reshape(-1,3).min(0))*500)
        scale_mm=max(5.,1000*np.linalg.norm(np.ptp(tri.reshape(-1,3),axis=0)))
        coeff_force=torch.full((B,len(dirs),digit_count,8),-2.,device='cuda',requires_grad=True)
        opt.add_param_group({'params':[coeff_force],'lr':.065})
    if transport:
        # With a rigid grasp the material wrist point is constant. Its world
        # acceleration is linear in that point for a fixed recorded transform.
        d2r=ten(np.diff(T[a:b,:3,:3],n=2,axis=0))
        d2x=ten(1000*np.diff(T[a:b,:3,3],n=2,axis=0))
        original_orientation=ten(W[sample,:3,:3])
        material_orientation=ten(T[sample,:3,:3])
    if pad_preload:
        # Model a yielding distal patch and retain an exterior clearance on the rest of the skin.
        allowance=np.zeros(len(ids),dtype=np.float32)
        for patch_ids in pads[:digit_count]:allowance[patch_ids]=.75
        allowance=ten(allowance)
    if housing:
        from appliance import shell
        casing,CM=shell(k);hframes=np.unique(np.linspace(a,b-1,9,dtype=int));xf=CM[hframes]@T[hframes]
        hx=ten(xf[:,:3,:3]);ht=ten(xf[:,:3,3]*1000)
    if contact_hulls is not None or native_field is not None:
        from scipy.spatial import ConvexHull
        eqs=[ConvexHull(v).equations for v in contact_hulls] if contact_hulls is not None else []
        hull_norm=[ten(eq[:,:3]) for eq in eqs];hull_d=[ten(eq[:,3]*1000) for eq in eqs]
        rng=np.random.default_rng(428);pair0=[];pair1=[]
        dom=sk.bones[sk.coeff[ids,:,3].argmax(1)]
        for bone_i in np.unique(dom):
            samples=np.flatnonzero(dom==bone_i)
            if len(samples)<3:continue
            pair0.extend(rng.choice(samples,48));pair1.extend(rng.choice(samples,48))
    if body_envelope:
        import body_path
        stride=np.unique(np.r_[np.linspace(a,b-1,17,dtype=int),a,b-1])
        spine_frame=g[stride,body_path.spine];material_frame=T[stride]
        chest=body_path.shape['chest']
        bx=ten(material_frame[:,:3,:3].transpose(0,2,1)@spine_frame[:,:3,:3]@chest.T)
        bt=ten(((material_frame[:,:3,3]-spine_frame[:,:3,3])[:,None]@spine_frame[:,:3,:3]@chest.T)[:,0]*1000)
        layer=ten(body_path.shape['z']*1000);outline=ten(body_path.shape['support']*1000);hull_dir=ten(body_path.normals.T)
    for it in range(350 if solid else 461):
        P,Q,t,rel,native=pose();vp=P.detach().cpu().numpy()*.001
        if it%6==0:
            obj=tensor(vp.reshape(-1,3));hit=tree.compute_closest_points(obj,nthreads=2);surf=hit['points'].numpy().reshape(vp.shape);nrm=hit['primitive_normals'].numpy().reshape(vp.shape)
            inside=tree.compute_signed_distance(obj,nthreads=2,nsamples=3).numpy().reshape(B,-1)<0
            nrm*=np.where(np.sum((vp-surf)*nrm,axis=2)<0,-1,1)[:,:,None]*np.where(inside,-1,1)[:,:,None]
            near=ten(surf*1000);N=ten(nrm)
        sd=((P-near)*N).sum(-1)
        if pad_preload:
            loss=42*torch.relu(-.05-(sd+allowance).amin(1)).square()+4*torch.relu(.28-sd-allowance).square().mean(1)
        else:loss=32*torch.relu(.15-sd.amin(1)).square()+3*torch.relu(.4-sd).square().mean(1)
        for digit in range(digit_count):
            dis=(P[:,pads[digit]]-goal[:,digit,None]).square().sum(-1);error=.5*dis+6*(sd[:,pads[digit]]-.4).square()
            if pad_preload:
                # Optimize finite patches of native skin with the correct outward surface normal and bounded deflection.
                ds=sd[:,pads[digit]]
                orientation=(N[:,pads[digit]]*nr[:,digit,None]).sum(-1)
                weights=torch.softmax(-dis/58.,dim=1)
                gap_target=-.47 if digit==0 else -.26
                pressure_estimate=torch.relu(.12-ds).clamp(max=1.05)
                loss+=(weights*(.22*dis+23*(ds-gap_target).square()+14*torch.relu(.65-orientation).square())).sum(1)
                contact_area=(torch.sigmoid((.17-ds)*4)*torch.sigmoid((ds+.9)*4)*torch.sigmoid((orientation-.4)*6)).sum(1)
                loss+=6*torch.relu(5-contact_area).square()+4*torch.relu(.26-(weights*pressure_estimate).sum(1)).square()
            else:loss+=error.topk(5,largest=False).values.mean(1)
        if contact_hulls is not None or native_field is not None:
            # Test real distal and palm skin plus lines across each convex simulated phalanx.
            pts=torch.cat((P,.5*(P[:,pair0]+P[:,pair1])),1)
            d=native_field(pts) if native_field is not None else torch.stack([(pts@H.T+off).amax(-1) for H,off in zip(hull_norm,hull_d)],dim=-1).amin(-1)
            loss+=80*torch.relu(-d.amin(1)-.35).square()+6*torch.relu(.22-d).square().mean(1)
            for i in range(digit_count):
                vals=d[:,pads[i]];site=(P[:,pads[i]]-goal[:,i,None]).square().sum(-1);wts=torch.softmax(-site/25,dim=-1)
                loss+=12*((vals+.12).square()*wts).sum(1)
        if body_envelope:
            probes=torch.cat((P[:,::10],t[:,None]),1)
            torso=probes[:,None]@bx[None]+bt[None,:,None]
            height=torso[...,2];level=((height-layer[0])/(layer[1]-layer[0])).clamp(0,len(layer)-1.00001);ii=level.long();ff=(level-ii)[...,None]
            support=outline[ii]+ff*(outline[ii+1]-outline[ii])
            clearance=torch.maximum((torso[...,:2]@hull_dir-support).amax(-1),torch.maximum(layer[0]-height,height-layer[-1]))
            loss+=18*torch.relu(6.-clearance.amin((1,2))).square()
        if view_direction is not None:
            # Keep the wrist and cuff to the side of the rays to the contact sites.
            eye_vec=ten(view_direction);sep=t[:,None]-goal;along=(sep*eye_vec[None,None]).sum(-1);lateral=(sep-along[:,:,None]*eye_vec).norm(dim=-1)
            loss+=6*torch.relu(62.-torch.maximum(lateral,12.-along)).square().mean(1)
        if table_floor is not None:
            tid=np.unique(np.linspace(a,b-1,9,dtype=int));up=ten(T[tid,2,:3]);tz=ten(T[tid,2,3]*1000)
            zz=torch.einsum('bvi,ti->bvt',P,up)+tz
            loss+=18*torch.relu(float(table_floor)*1000+.3-zz.amin((1,2))).square()
        if housing:
            sites=P[:,::6];wall_points=torch.einsum('fij,bvj->bfvi',hx,sites)+ht[None,:,None,:]
            if it%5==0:
                pts_world=wall_points.detach().cpu().numpy()*.001;points=tensor(pts_world.reshape(-1,3));found=casing.compute_closest_points(points,nthreads=2)
                refp=found['points'].numpy().reshape(pts_world.shape);nrm=found['primitive_normals'].numpy().reshape(pts_world.shape);inside=casing.compute_signed_distance(points,nthreads=2,nsamples=3).numpy().reshape(pts_world.shape[:-1])<0
                signs=np.where(((pts_world-refp)*nrm).sum(-1)<0,-1,1)*np.where(inside,-1,1)
                wallN=ten(nrm*signs[...,None]);wallP=ten(refp*1000)
            sdwall=((wall_points-wallP)*wallN).sum(-1);loss+=38*torch.relu(1.1-sdwall.amin((1,2))).square()+4*torch.relu(1.8-sdwall).square().mean((1,2))
        if force_balance:
            pts=[];norm=[]
            for d,pad in enumerate(pads[:digit_count]):
                dsite=P[:,pad]-goal[:,d,None]
                error=.5*dsite.square().sum(-1)+6*(sd[:,pad]-.35).square()
                weights=torch.softmax(-error/8.,dim=1)
                pts.append((P[:,pad]*weights[:,:,None]).sum(1))
                norm.append(torch.nn.functional.normalize((-N[:,pad]*weights[:,:,None]).sum(1),dim=-1))
            contact_pt=torch.stack(pts,1);ax=torch.stack(norm,1)
            tangent=torch.nn.functional.normalize(torch.cross(ax,I[ax.abs().argmin(2)],dim=2),dim=2)
            binorm=torch.cross(ax,tangent,dim=2);theta=torch.arange(8,device='cuda')*np.pi/4
            cones=ax[:,:,None,:]+.45*(tangent[:,:,None,:]*torch.cos(theta)[None,None,:,None]+binorm[:,:,None,:]*torch.sin(theta)[None,None,:,None])
            coeffs=torch.nn.functional.softplus(coeff_force);force=torch.einsum('bgde,bdei->bgdi',coeffs,cones)
            torque=torch.cross((contact_pt-com)[:,None,:,:].expand_as(force)/scale_mm,force,dim=-1).sum(2)
            loss+=220*(force.sum(2)-grav[None]).square().sum(-1).amax(1)+1200*torque.square().sum(-1).amax(1)+.08*coeffs.sum((2,3)).mean(1)
        proj=native@planes;low=torch.stack([proj[:,ii].amin(1) for ii in dg],1);high=torch.stack([proj[:,ii].amax(1) for ii in dg],1);gap=torch.maximum(low[:,ia]-high[:,ib],low[:,ib]-high[:,ia]).amax(2)
        loss+=7*torch.relu(1.45-gap).square().sum(1)
        order_axis=ten(unit(trs[12].cpu().numpy()-trs[3].cpu().numpy()));centers=torch.stack([native[:,ii].mean(1) for ii in pads[1:]],1);loss+=14*torch.relu(2.3-centers.diff(dim=1)@order_axis).square().sum(1)
        loss+=24*torch.relu((t[:,None]-shoulder).norm(dim=-1)-span+2).square().amax(1)+.0035*(t[:,None]-origW).square().sum(-1).mean(1)+.7*(q-q0).square().sum(1)+.2*rv.square().sum(1)
        if transport:
            if len(d2x):
                accel=(torch.einsum('fij,bj->bfi',d2r,t)+d2x).norm(dim=2)
                worst=accel.topk(max(1,int(.03*len(d2x))),dim=1).values
                loss+=2.5*torch.relu(worst-8).square().mean(1)
            # Discourage grasps that would rotate the wrist through its stop.
            angles=material_orientation[None]@Q[:,None]
            loss+=9*(angles-original_orientation).square().sum((-1,-2)).mean(1)
        if finger_policy is not None:
            from finger_coordination import loss as coordination_loss
            loss+=3200*coordination_loss(q,torch,finger_policy)
        opt.zero_grad();loss.mean().backward();opt.step()
        with torch.no_grad():q.clamp_(lo,hi)
        if it in (240,365,422):
            for pg in opt.param_groups:pg['lr']*=.42
    p,Q,t,rel,_=pose();Q,t,rel=[v.detach().cpu().numpy() for v in (Q,t,rel)];rank=np.argsort(loss.detach().cpu().numpy());best=None
    for i in rank:
        surf=np.eye(4);surf[:3,:3]=Q[i];surf[:3,3]=t[i]*.001
        full=x.copy();W1=T@surf;delta=np.linalg.inv(W)@W1;delta[:a]=delta[a];delta[b:]=delta[b-1]
        fr=np.arange(len(x));blend=ease((fr-a+28)/28)*ease((b+26-fr)/27)
        for h,ee in enumerate(specs[k]['windows']):
            if h==j or ee['side']!=e['side']:continue
            aa,bb=ee.get('start',ee.get('begin')),ee.get('end_exclusive',ee.get('end'))
            if ee.get('object') and ee['object']==e.get('object') and max(a,aa)<min(b,bb):continue
            blend[aa:bb]=0
        desired=W.copy();desired[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(delta[:,:3,:3]).as_rotvec()*blend[:,None]).as_matrix();desired[:,:3,3]+=(W[:,:3,:3]@(delta[:,:3,3]*blend[:,None])[:,:,None])[:,:,0]
        solve_g=g
        if pad_preload:
            from girdle_reach import protract
            solve_g=protract(full,g,s,desired,prior['parents'],names,fk,z['world_transform'])
        realize(full,solve_g,s,desired);fingers(full,js,rel[i],blend);fg=fk(full[sample],prior['parents'],z['world_transform'])
        bad=0;maximum=0;gaps=0
        for idx,G in zip(sample,fg):
            points=sk.points(G);M=np.linalg.inv(T[idx]);pobj=points*.001@M[:3,:3].T+M[:3,3]
            from parts import near_target
            bad+=int(bool(crossings(points,sk,G,s)))*5
            if not solid:bad+=int(not near_target(k,V,j,points,tree,M,sk,m))
            count,pa,gap=contact(points,sk,tree,M,'grasp');bad+=int(not count)
            maximum=max(maximum,-1000*float(tree.compute_signed_distance(tensor(pobj),nthreads=1,nsamples=3).numpy().min()));gaps+=gap
        from grade import limits
        arm=[names.index(s+'_'+name) for name in ('Upperarm','Forearm','Hand')]
        angles=np.rad2deg(R.from_matrix((prior['rest'][arm,:3,:3].transpose(0,2,1)@full[sample][:,arm,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,3)
        over=np.maximum(0,angles-np.array([limits(names[ix])[0] for ix in arm])).max()
        loadpen=0.
        if force_balance:
            from support_test import try_support
            vertices=tri.reshape(-1,3);center=(vertices.min(0)+vertices.max(0))*.5;radius=np.linalg.norm(np.ptp(vertices,axis=0))
            for h in np.unique(np.linspace(0,len(sample)-1,4,dtype=int)):
                idx=sample[h];wl,wh=try_support(tree,np.linalg.inv(T[idx]),fg[h],[s],center,radius,T[idx,2,:3])
                loadpen+=min(30.,wl if wl is not None else 30.)
        grade=(bad,round(max(0,maximum-2.2),1),round(loadpen,2),float(loss[i].detach().cpu())+.55*over**2,gaps)
        dynamic={}
        if candidate_grade is not None:
            grade,dynamic=candidate_grade(full,grade,int(i))
        if best is None or grade<best[0]:best=(grade,full,dict(event=j,dynamics=dynamic,seed=labels[i],material_wrist=surf.tolist(),fingers=rel[i].tolist(),contact_targets_mm=np.asarray(targets)[i].tolist(),opening_radius_m=m.get('opening_radius_m'),affordance=m.get('intent',m['kind']),selection=grade))
    x[:]=best[1];print(k,j,best[0],flush=True);return best[2]

def solve(k):
    parent='overnight_contact' if worker_path(k,'overnight_contact').is_file() else plan[k]['variant']
    z=dict(np.load(worker_path(k,parent)));x=z['local'].copy();choices=[]
    for j,e in enumerate(specs[k]['windows']):
        choices.append(fit_grip(k,j,e,x,z,fk(x,prior['parents'],z['world_transform'])))
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(key=k,parent=parent,parent_sha256=sha(worker_path(k,parent)),solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'),events=choices),ensure_ascii=False))
    evaluate(k,V);assess((V,k));audit_part((k,V));print(k,summarize(k,V)['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k in ['hang_the_cup_on_rack_right_arm','hang_the_cup_on_rack_left_arm','organize_the_colorful_cups','watering_plants_right_arm','watering_plants_left_arm']:
        try:solve(k)
        except Exception:traceback.print_exc()
