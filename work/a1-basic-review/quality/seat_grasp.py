"""Plan the reverse opening path of a fixed grasp in object coordinates before arm IK."""
from part_grasp import *
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from solve_hoi import rotation
from transfer_wrap import fit_wrist


def plan(case, root, variant):
    key,name,prior=CASES[case]
    dr=HERE/key
    previous=root/key/('solid-'+case+'-0')
    probe=dict(np.load(previous/'probe.npz'))
    T=probe['T'].astype(float); b,e=int(probe['b']),int(probe['e']); n=len(T)
    seed=dict(np.load(dr/'worker.npz')); h=Human()
    prev=dict(np.load(previous/'worker.npz'))
    ref=ArmSkin(h,'L',prev['local'],prev['world_transform'],True)
    arm=ArmSkin(h,'L',seed['local'],seed['world_transform'],True)
    f=int(b+(e-b)*[.3,.55,.72,.15][variant%4])
    m=19
    ids=torch.full((m,),f,dtype=torch.long,device='cuda')
    qref=ref.params()[ids].detach()
    p,g=ref.vertices(ids,q=qref,coef=ref.coeff[:,:5])
    wrist=g[:,ref.ids[ref.js[3]]].detach()
    base=tensor(np.linalg.inv(T[f]))@wrist
    geom=solid_grid([v for k,v in probe.items() if k.startswith('obj_')],torch.eye(4,device='cuda').expand(m,4,4))
    meta=read(dr/'affordance'/prior/'targets.json')
    tips=np.array(meta['points_object_m']); digits=meta['digits']
    up=T[0,2,:3];vertices=np.concatenate([v for k,v in probe.items() if k.startswith('obj_')])
    if case=='bottle':
        center=vertices.mean(0)
        normal=tips-center
        normal-=np.outer(normal@up,up)
        exterior=base[0,:3,3].cpu().numpy()-center
        exterior-=up*(exterior@up)
    else:
        normal=np.zeros_like(tips);normal[:,0]=np.sign(tips[:,0]-tips[:,0].mean())
        exterior=np.array([-.4,0,1.])
    exterior=exterior/np.linalg.norm(exterior)
    if variant:
        # Initialize from an upright cylindrical grasp or an index hook under the
        # handle bridge, independent of the robot's original approach orientation.
        if case=='bottle':
            horizontal=np.array([1.,0.,0.])@T[0,:3,:3]
            forward=np.cross(up,horizontal)
            angle=np.deg2rad(np.array([-62,62,42,54,64])+(variant-1)*17)
            normal=np.cos(angle[:,None])*horizontal+np.sin(angle[:,None])*forward
            mid=np.array([0.,0.,.009])
            tips=mid+.049*normal+np.array([.018,.029,.010,-.010,-.026])[:,None]*up
            palm_target=mid-.050*horizontal-.018*forward
            exterior=-horizontal-.45*forward
            finger_seed=np.r_[[-.1,.27,.22,.45,.5],np.tile([0.,.68,.87],4)]
        else:
            tips=np.array([[-.002,.057,.034],[.002,.042,.034],[-.002,.030,.052]])
            normal=np.array([[0.,1.,0.],[0.,-1.,0.],[-1.,0.,0.]])
            palm_target=np.array([-.050,.023,.062])
            exterior=np.array([-1.,0.,.24])
            finger_seed=np.r_[[.0,.4,.48,.38,.4],np.tile([0.,.75,1.05],4)]
        exterior/=np.linalg.norm(exterior)
        qref[:,9:]=tensor(finger_seed)
        vv,gg=ref.vertices(ids,q=qref,coef=ref.coeff[:,:ref.count])
        original=(vv[0]-wrist[0,:3,3])@wrist[0,:3,:3]
        palm=original[np.flatnonzero(ref.dom[:ref.count]==ref.js[3])].mean(0)
        P=np.vstack([original[digits].cpu().numpy(),palm.cpu().numpy()])
        Q=np.vstack([tips,palm_target])
        uu,ss,vh=np.linalg.svd((P-P.mean(0)).T@(Q-Q.mean(0)))
        uu[:,-1]*=np.linalg.det(uu@vh)
        A=(uu@vh).T
        base[:,:3,:3]=tensor(A);base[:,:3,3]=tensor(Q.mean(0)-A@P.mean(0))
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    u=np.linspace(0,1,m)
    opened=1-ease((u-.45)/.55)
    farther=1-ease(u/.67)
    offset=.075*farther[:,None]*exterior
    sign=.0015 if variant<2 else .0022
    way=tensor(tips[None]+normal[None]*(opened*.025-sign*(1-opened))[:,None,None]+offset[:,None])
    theta=tensor(np.zeros((m,3))).requires_grad_()
    disp=tensor(offset/.06).requires_grad_()
    fingers=qref[:,9:].clone().requires_grad_()
    weights=tensor(ease((u-.75)/.25))
    opt=torch.optim.Adam([theta,disp,fingers],lr=.016)
    # Collisions on the entire native hand, with fresh index sets of closest skin per digit.
    mask=[np.flatnonzero(np.isin(ref.dom,[h.idx('L_'+h.fingers[j]+str(s)) for s in (2,3)])) for j in digits]
    def state(cols):
        q=project_params(torch.cat([qref[:,:9],fingers],1))
        pts=ref.vertices(ids,q=q,coef=ref.coeff[:,cols].contiguous())[0]
        vv=(pts-wrist[:,None,:3,3])@wrist[:,:3,:3]
        orientation=rotation(theta)@base[:,:3,:3]
        origin=base[:,:3,3]+.06*disp
        return vv@orientation.transpose(1,2)+origin[:,None],q,orientation,origin
    for it in range(750):
        if it in (420,630):opt.param_groups[0]['lr']*=.46
        if it%40==0:
            with torch.no_grad():
                allidx=np.arange(len(ref.dom))
                v=state(allidx)[0]
                g=sdf(v,geom)
                collision=g.amin(0).cpu().numpy()
                idx=np.unique(np.r_[np.arange(5),np.concatenate([i[np.argsort(collision[i])[:28]] for j in np.unique(ref.dom) for i in [np.flatnonzero(ref.dom==j)]]),np.concatenate(mask),np.arange(0,len(ref.dom),17)])
                groups=[np.flatnonzero(np.isin(idx,i)) for i in mask]
        v,q,ori,origin=state(idx)
        gap=sdf(v,geom)
        loss=35*(v[:,digits]-way).square().sum(2).mean()
        for j,cols in enumerate(groups):
            # Six skin vertices must seat on each target patch. The rest of the hand
            # has a separate exclusion term. Contact stays spread over the phalanx.
            diff=v[:,cols]-way[:,j,None]
            near=diff.square().sum(2).topk(6,largest=False).indices
            patch=diff.gather(1,near[:,:,None].expand(-1,-1,3))
            loss+=35*patch.square().sum(2).mean()
            sg=torch.gather(gap[:,cols],1,near)
            loss+=125*(weights[:,None]*(sg+sign).square()).mean()
        safe=tensor(.005*opened-.0014*(1-opened))
        depth=(safe[:,None]-gap).relu()
        loss+=2900*depth.amax(1).square().mean()+150*depth.topk(16,dim=1).values.square().mean()
        if variant and case=='mug':
            idx2=np.flatnonzero(ref.dom[idx]==h.idx('L_Index2'))
            if len(idx2):
                bridge=tensor(np.array([-.006,.032,.034])[None]+offset)
                loss+=38*(v[:,idx2].mean(1)-bridge).square().sum(1).mean()
        loss+=.00012*(q[:,9:]-qref[:,9:]).square().mean()+.00018*theta.square().mean()
        for par in [fingers,theta,disp]:
            loss+=.018*torch.diff(par,dim=0).square().mean()+.1*torch.diff(par,n=2,dim=0).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():fingers.copy_(project_params(torch.cat([qref[:,:9],fingers],1))[:,9:])
    _,q,ori,origin=state(idx)
    def interpolate(ys,x):
        return PchipInterpolator(u,ys,axis=0)(x)
    t=np.arange(n)
    # Reserve a brief, smooth release after the bottle regains table support.
    leave=e-5 if case=='bottle' else e-2
    finish=min(n-1,leave+(9 if case=='bottle' else 17))
    phase=ease((t-b+43)/40)*(1-ease((t-leave)/(finish-leave)))
    reach=ease((t-b+72)/24)*(1-ease((t-finish)/18))
    H=np.tile(np.eye(4),(n,1,1))
    H[:,:3,:3]=Rotation.from_rotvec(interpolate(theta.detach().cpu().numpy(),phase)).as_matrix()@base[0,:3,:3].cpu().numpy()
    H[:,:3,3]=interpolate(origin.detach().cpu().numpy(),phase)
    F=interpolate(q[:,9:].detach().cpu().numpy(),phase)
    orig=arm.vertices(coef=arm.coeff[:,:1])[1][:,arm.ids[arm.js[3]]].cpu().numpy()
    W=T@H
    rel=Rotation.from_matrix(orig[:,:3,:3].transpose(0,2,1)@W[:,:3,:3]).as_rotvec()
    W[:,:3,:3]=orig[:,:3,:3]@Rotation.from_rotvec(rel*reach[:,None]).as_matrix()
    W[:,:3,3]=orig[:,:3,3]+reach[:,None]*(W[:,:3,3]-orig[:,:3,3])
    F=arm.params().cpu().numpy()[:,9:]*(1-reach[:,None])+F*reach[:,None]
    out=root/key/f'solid-{case}-{variant+1}'
    out.mkdir(exist_ok=True)
    result=fit_wrist(arm,seed,W,F,reach)
    np.savez_compressed(out/'worker.npz',**result)
    export_probe(probe,h,result,None,out/'probe.npz')
    realized=ArmSkin(h,'L',result['local'],result['world_transform'],False)
    np.savez_compressed(out/'goal.npz',wrist=W,fingers=F,weight=reach)
    actual=realized.vertices(coef=realized.coeff[:,:1])[1][:,realized.ids[realized.js[3]]].cpu().numpy()
    write(out/'fit.json',{'family':meta['family'],'digits':digits,'points_object_m':tips.tolist(),'source_static_frame':f,'peak_wrist_fit_error_mm':float((np.linalg.norm(W[:,:3,3]-actual[:,:3,3],axis=1)*1000).max())})
    print(out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=CASES);p.add_argument('output',type=Path);p.add_argument('variant',type=int)
    a=p.parse_args();plan(a.case,a.output,a.variant)
