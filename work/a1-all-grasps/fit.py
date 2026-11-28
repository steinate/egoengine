"""Fit bounded native fingers to opposed material patches throughout the recorded grasp.

All optimization is in the original wrist frame, in mm. A bounded wrist shift is
realized afterwards by length-preserving arm IK. Source materials and cameras
are read-only. Exact native-triangle audits are separate from the fitting loss.
"""
import sys
from pathlib import Path
requested=sys.argv[1:]
from review import *
from audit import DIGITS
from arms import turn
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0,str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'))
import torch
F=torch.nn.functional
torch.set_num_threads(1)
def ten(x):return torch.as_tensor(np.array(x),device='cuda',dtype=torch.float32)
def axis(j,t):
    a=torch.zeros(t.shape+(3,3),device=t.device)
    u,v=(j+1)%3,(j+2)%3
    a[...,j,j]=1;a[...,u,u]=a[...,v,v]=t.cos()
    a[...,v,u]=t.sin();a[...,u,v]=-t.sin()
    return a
def digitrot(q,sign):
    # q: thumb XYZ, PIP/DIP, followed by four MCP spread/flex, PIP/DIP.
    seq=[axis(0,q[:,0])@axis(1,q[:,1]*sign)@axis(2,q[:,2]*sign),axis(2,q[:,3]*sign),axis(2,q[:,4]*sign)]
    for i in (5,9,13,17):
        seq.extend([axis(0,q[:,i])@axis(2,q[:,i+1]*sign),axis(2,q[:,i+2]*sign),axis(2,q[:,i+3]*sign)])
    return torch.stack(seq,1)
dirs=unit(np.random.default_rng(412).normal(size=(56,3)))
def model_target(P,sk,tree,M,mode,feat=None):
    # Query the native target in a neighborhood of the original patch. Sample
    # possible approach directions from both sides to resolve ambiguous thin surfaces.
    tips=np.stack([P[ix].mean(0) for ix in sk.tip])
    origin=.5*(tips[0]+tips[1:3].mean(0))
    if feat is not None: origin=feat
    probes=np.concatenate([tips,origin[None],origin+dirs*16,origin+dirs*32,origin+dirs*52,origin+dirs*77])
    V=probes*.001@M[:3,:3].T+M[:3,3]
    res=tree.compute_closest_points(tensor(V),nthreads=1)
    surf=res['points'].numpy();normal=res['primitive_normals'].numpy()
    normal*=np.where(np.sum((V-surf)*normal,axis=1,keepdims=True)<0,-1,1)
    pt=(surf-M[:3,3])@M[:3,:3]*1000;n=normal@M[:3,:3]
    # Favor smooth object-frame patches near the source contact region.
    ds=np.linalg.norm(pt[None]-tips[:,None],axis=-1)
    if mode=='push':
        ids=ds.argmin(1);return pt[ids],n[ids],np.array([0,1,1,0,0])
    vect=pt[None,:,:]-pt[:,None,:];L=np.linalg.norm(vect,axis=-1);u=vect/np.maximum(.001,L[:,:,None])
    d0=(u*n[:,None,:]).sum(-1);d1=(u*n[None,:,:]).sum(-1)
    valid=(n@n.T<-.40)&(d0<-.20)&(d1>.20)&(L>1.5)&(L<88)
    if mode=='cloth pinch':
        # Thin surfaces have negligible modeled thickness. Fit opposite sides
        # of measured cloth near the recorded material rather than another fold.
        i=np.argmin(np.linalg.norm(pt-origin,axis=1))
        N=n[i]*np.sign((tips[0]-tips[1])@n[i] or 1.)
        return np.tile(pt[i],(5,1)),np.array([N,-N,-N,-N,-N]),np.array([1,1,0,0,0])
    cost=ds[0,:,None]+ds[1,None,:]+.18*ds[2,None,:]+.20*np.linalg.norm(pt-origin,axis=1)[:,None]
    if not np.any(valid):raise ValueError('no opposed exterior patches within native grasp span')
    i,j=np.unravel_index(np.where(valid,cost,np.inf).argmin(),valid.shape)
    ids=[i,j];mask=[1,1]
    for d in range(2,5):
        candidates=valid[i]&(n@n[j]>.5)&(np.linalg.norm(pt-pt[j],axis=1)<48)
        ix=np.argmin(np.where(candidates,ds[d],np.inf));ids.append(ix)
        mask.append(int(d==2 and candidates.any() and ds[d,ix]<38 and np.linalg.norm(pt[ix]-pt[j])>9))
    return pt[ids],n[ids],np.array(mask)

def solve_side(k,side,x,z,g,row,before,policy=None):
    sk=skins[side];jn=np.array([[names.index(side+'_'+d+str(i)) for i in (1,2,3)] for d in DIGITS])
    sign=1 if side=='R' else -1
    evs=[(j,e) for j,e in enumerate(row['windows']) if e['side'][0].upper()==side]
    if not evs and not before['cross'][side]:return {}
    geo=Geometry(run,dict(row['input'],key=k))
    n=len(x);starts=set([0,n-1]);targets={}
    for j,e in evs:
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
        starts.update([a,b-1,max(0,a-3),min(n-1,b+2)])
        targets[j]=target_for(geo,e,z)
    frames=np.unique(np.r_[np.arange(0,n,7),list(starts)]).astype(int)
    W=g[:,names.index(side+'_Hand')];orig=x[frames][:,jn.flatten()]
    rest=prior['rest'][jn.flatten(),:3,:3]
    rel=rest.transpose(0,2,1)@orig[:,:,:3,:3]
    def ang(i,seq):return Rotation.from_matrix(rel[:,i]).as_euler(seq)
    params=[*(ang(0,'XYZ')*[1,sign,sign]).T,sign*ang(1,'ZYX')[:,0],sign*ang(2,'ZYX')[:,0]]
    for h in [3,6,9,12]:params.extend([ang(h,'XYZ')[:,0],ang(h,'XYZ')[:,2]*sign,ang(h+1,'ZYX')[:,0]*sign,ang(h+2,'ZYX')[:,0]*sign])
    low=ten(np.deg2rad([-54,-68,-54,-2,-2]+[-19,-3,-2,-2]*4))
    high=ten(np.deg2rad([54,68,81,99,81]+[19,93,99,81]*4))
    q0=ten(np.stack(params,1)).clamp(low,high);q=q0.clone().requires_grad_()
    shift=torch.zeros((len(frames),3),device='cuda',requires_grad=True)
    bones={b:i for i,b in enumerate(sk.bones)}
    wr=np.linalg.inv(W[frames]);startG=wr[:,None]@g[frames][:,sk.bones]
    translation=ten(orig[:,:,:3,3]*1000);baseR=ten(rest)
    init=ten(startG[:,:,:3,:3]);pos0=ten(startG[:,:,:3,3]*1000)
    ids=np.unique(np.r_[np.arange(0,len(sk.coef),6),np.concatenate([t[::3] for t in sk.tip])])
    weights=ten(sk.coeff[ids,:,3]);offset=ten(sk.coeff[ids,:,:3]*1000)
    finger_group=[np.flatnonzero(np.isin(ids,s)) for s in sk.digit]
    pads=[np.flatnonzero(np.isin(ids,s)) for s in sk.tip]
    order=[[bones[b] for b in js] for js in jn]
    def pose():
        RR=baseR@digitrot(q,sign)
        rot=init.clone();pos=pos0.clone()
        for layer in range(3):
            loc=np.arange(5)*3+layer
            bi=[o[layer] for o in order]
            if layer==0:
                parentR=torch.eye(3,device='cuda')[None,None]
                parentP=torch.zeros(3,device='cuda')
            else:
                pi=[o[layer-1] for o in order];parentR=rot[:,pi];parentP=pos[:,pi]
            rot[:,bi]=parentR@RR[:,loc]
            pos[:,bi]=parentP+(parentR@translation[:,loc,:,None]).squeeze(-1)
        return torch.einsum('fbij,vbj->fvi',rot,offset)+torch.einsum('fbi,vb->fvi',pos,weights)+shift[:,None]
    anchors=np.zeros((len(frames),5,3));normals=np.zeros_like(anchors);mask=np.zeros(anchors.shape[:2]);active={};errors=[];recipes=[]
    for j,e in evs:
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));mode=response(k,e)
        idx=np.flatnonzero((frames>=a)&(frames<b));mid=idx[len(idx)//2];ref=int(frames[mid]);target=targets[j];tree,M=target(ref)
        try:
            points=sk.points(g[ref])
            pts,nrm,ms=(model_target(points,sk,tree,M,mode) if policy is None else policy.anchors(j,points,sk,tree,M,mode))
        except ValueError as exc: errors.append([j,str(exc)]);continue
        obj=pts*.001@M[:3,:3].T+M[:3,3];ns=nrm@M[:3,:3].T
        recipes.append(dict(index=j,mode=mode,frame=ref,points_material_m=obj.tolist(),normals_material=ns.tolist(),digits=ms.tolist()))
        for i in idx:
            f=int(frames[i]);tree,inv=target(f)
            if mode=='cloth pinch':
                pnew,nnew,_=(model_target(sk.points(g[f]),sk,tree,inv,mode) if policy is None else policy.anchors(j,sk.points(g[f]),sk,tree,inv,mode))
            else:pnew=(obj-inv[:3,3])@inv[:3,:3]*1000;nnew=ns@inv[:3,:3]
            anchors[i]=(pnew-W[f,:3,3]*1000)@W[f,:3,:3];normals[i]=nnew@W[f,:3,:3];mask[i]=ms
            active[i]=(tree,inv)
    A,N,mask=ten(anchors),ten(normals),ten(mask);planes=ten(np.r_[np.eye(3),dirs[:32]]).T
    opt=torch.optim.Adam([{'params':[q],'lr':.036},{'params':[shift],'lr':.85}]);env=None
    # Separation of native digit hulls uses several directions to allow an
    # anatomically curved wrap without prescribing parallel finger planes.
    pairs=list(combinations(range(5),2));aidx=[j for j,_ in pairs];bidx=[j for _,j in pairs]
    for it in range(118):
        opt.zero_grad();P=pose();proj=P@planes
        lows=torch.stack([proj[:,ii].amin(1) for ii in finger_group],1);highs=torch.stack([proj[:,ii].amax(1) for ii in finger_group],1)
        gaps=torch.maximum(lows[:,aidx]-highs[:,bidx],lows[:,bidx]-highs[:,aidx]).amax(2)
        loss=7*(2.5-gaps).relu().square().sum(1).mean()
        for d,pad in enumerate(pads):
            D=P[:,pad]-A[:,d,None];s=(D*N[:,d,None]).sum(-1)
            radial=(D-s[:,:,None]*N[:,d,None]).square().sum(-1)
            pos=(s-1.1).square()+.27*radial
            loss+=(pos.topk(4,largest=False).values.mean(1)*mask[:,d]).mean()
        if it in (0,15,40,72,97):
            v=P.detach().cpu().numpy();near=np.zeros_like(v);nn=np.zeros_like(v)
            for i,(tree,inv) in active.items():
                f=frames[i];vp=(v[i]@W[f,:3,:3].T+W[f,:3,3]*1000)*.001@inv[:3,:3].T+inv[:3,3]
                reply=tree.compute_closest_points(tensor(vp),nthreads=1)
                pts=reply['points'].numpy();normal=reply['primitive_normals'].numpy()
                if any(e.get('vertex') is not None for _,e in evs):sgn=np.sign(((vp-pts)*normal).sum(-1,keepdims=True))
                else:
                    inside=tree.compute_signed_distance(tensor(vp),nthreads=1,nsamples=3).numpy()<0
                    sgn=np.where(inside,-1.,1.)[:,None]*np.where(((vp-pts)*normal).sum(-1,keepdims=True)<0,-1.,1.)
                nn[i]=(normal*sgn)@inv[:3,:3]@W[f,:3,:3]
                near[i]=((pts-inv[:3,3])@inv[:3,:3]-W[f,:3,3])@W[f,:3,:3]*1000
            env=(ten(near),ten(nn))
        depth=(-((P-env[0])*env[1]).sum(-1)).relu()
        loss+=2.5*depth.amax(1).square().mean()+.015*shift.square().mean()+.36*(q-q0).square().mean()
        loss+=4*(q.diff(dim=0)).square().mean()+.06*shift.diff(dim=0).square().mean()
        if policy is not None:
            loss+=policy.temporal_and_order(P,pads,translation,frames,q,shift)
        loss.backward();opt.step()
        with torch.no_grad():q.clamp_(low,high);shift.clamp_(-55,55)
        if it==80:
            for group in opt.param_groups:group['lr']*=.45
    full=np.arange(n)
    qs=PchipInterpolator(frames,q.detach().cpu().numpy(),axis=0)(full)
    sh=PchipInterpolator(frames,shift.detach().cpu().numpy(),axis=0)(full)
    # Smooth small variations between keyframes, retaining native joint limits.
    qs=gaussian_filter1d(qs,1.2,axis=0,mode='nearest')
    sh=gaussian_filter1d(sh,1.5,axis=0,mode='nearest')
    x[:,jn.flatten(),:3,:3]=rest@digitrot(ten(qs),sign).detach().cpu().numpy()
    S,el,hand=[names.index(side+'_'+b) for b in ('Upperarm','Forearm','Hand')]
    p,E,w=[g[:,i,:3,3] for i in (S,el,hand)];dest=w+(W[:,:3,:3]@sh[:,:,None])[:,:,0]*.001
    axis0=unit(w-p);axis1=unit(dest-p);l=np.linalg.norm(E-p,axis=1);l2=np.linalg.norm(w-E,axis=1)
    dist=np.clip(np.linalg.norm(dest-p,axis=1),abs(l-l2)+1e-5,l+l2-1e-5);w1=p+dist[:,None]*axis1
    proj=(l*l-l2*l2+dist*dist)/(2*dist);r=np.sqrt(np.maximum(0,l*l-proj*proj))
    pole=unit(E-p-((E-p)*axis0).sum(1)[:,None]*axis0);pnew=(turn(axis0,axis1)@pole[:,:,None])[:,:,0]
    el1=p+proj[:,None]*axis1+r[:,None]*pnew
    upper=turn(E-p,el1-p)@g[:,S,:3,:3];fore=turn(w-E,w1-el1)@g[:,el,:3,:3]
    x[:,S,:3,:3]=g[:,prior['parents'][S],:3,:3].transpose(0,2,1)@upper
    x[:,el,:3,:3]=upper.transpose(0,2,1)@fore;x[:,hand,:3,:3]=fore.transpose(0,2,1)@W[:,:3,:3]
    return dict(events=recipes,unresolved=errors)
def fit(k):
    row=specs[k];before=read(folder/'before'/(k+'.json'));m=row['input'];z=dict(np.load(m['worker']));x=z['local'].copy()
    g=fk(x,prior['parents'],z['world_transform']);out=folder/'candidate'/k;out.mkdir(parents=True,exist_ok=True)
    recipes={s:solve_side(k,s,x,z,g,row,before) for s in 'LR'}
    np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    (out/'config.json').write_text(json.dumps(dict(source=row,solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'),sides=recipes),ensure_ascii=False))
    print('solved',k,flush=True)
if __name__=='__main__':
    for k in requested or list(specs):
        if k.startswith('pour_'):continue
        try:fit(k)
        except Exception:traceback.print_exc()
