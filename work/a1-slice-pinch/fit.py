"""Fit native Worker fingertips to ordered, opposing surface patches in the slice frame."""
import json,sys
from pathlib import Path
out=Path(__file__).resolve().parent;run=out.parent
sys.path.extend([str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'),str(run/'a1-conveyor-grip'),str(run/'a1-slender-grip')])
from geometry import *
from audit import DIGITS
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
key='pick_ham_sandwich_on_conveyor';prior=dict(np.load(run/'human41/output/worker-mocap-prior.npz'))
root=run/'a1-all-grasps';orig=dict(np.load(root/'locked'/key/'worker.npz'))
objects=run/'a1-hoi-quality'/key/'objects'
cfg=json.loads((run/'a1-conveyor-grip/final'/key/'config.json').read_text())
t=lambda x:torch.as_tensor(np.array(x),device='cuda',dtype=torch.float)
def rot(v):
    a,b,c=v.unbind(-1);z=a*0;K=torch.stack((z,-c,b,c,z,-a,-b,a,z),-1).reshape(*a.shape,3,3)
    n=torch.linalg.norm(v,dim=-1)[...,None,None]
    return torch.eye(3,device=v.device)+torch.sinc(n/np.pi)*K+.5*torch.sinc(n/(2*np.pi))**2*(K@K)
def register(p,q,weight):
    weight=weight/weight.sum();pc=weight@p;qc=weight@q
    u,_,vh=np.linalg.svd((p-pc).T@(weight[:,None]*(q-qc)))
    u[:,-1]*=np.linalg.det(u@vh);M=(u@vh).T
    return M,qc-M@pc
def field(path):
    z=np.load(path);lo=t(z['lo']*1000);hi=t(z['hi']*1000);grid=t(z['dist']*1000)[None,None]
    def distance(p):
        uv=(p-lo)/(hi-lo)*2-1;cl=uv.clamp(-1,1)
        d=F.grid_sample(grid,cl[None,None],align_corners=True,padding_mode='border')[0,0,0]
        return d+torch.linalg.norm((uv-cl)*(hi-lo)/2,dim=-1)
    return distance
def fit(ev):
    side=ev['side'];obj=ev['object'];start=ev['start'];donor=start+12;skinpath=run/'a1-slender-grip'/('skin-'+side+'.npz');sk=Skin(skinpath,prior,side);pa,pads,area=pad_geometry(prior,sk,skinpath,side)
    names=sk.names;wr=names.index(side+'_Hand');js=np.array([names.index(side+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]).reshape(5,3)
    ori=orig['local'][donor];G=fk(orig['local'][donor:donor+1],prior['parents'],orig['world_transform'])[0];iw=np.linalg.inv(G[wr]);base=iw@G
    P=sk.points(G)@iw[:3,:3].T+iw[:3,3]*1000
    for j,pad in enumerate(pads):
        tip=P[sk.tip[j]].mean(0);jo=base[js[j,-1],:3,3]*1000;axis=unit(tip-jo);dist=P[pad]@axis;pads[j]=pad[dist>=np.percentile(dist,42)]
    seedpts=np.stack([P[p].mean(0) for p in pads])
    edge=np.array(ev['point_edge_local_mm']);normal=np.array(ev['thumb_face_normal']);outer=np.array(ev['outward_local']);tan=np.array(ev['tangent_local'])
    tf,sdf=field_data(objects/obj/'field.npz');W=(np.linalg.inv(tf[donor])@G[wr]);W[:3,3]*=1000
    geom=objects/obj/'field.npz';ds=field(geom);sf=field(objects/ev['support']/'field.npz')
    st=np.load(objects/ev['support']/'field.npz')['T'];support=np.linalg.inv(st[start])@tf[start]
    Mr=[];Tr=[];goals=[];signs=[];ts=[];pars=[]
    if '--side-edge' in sys.argv:
        # Approach the open side beside the rack, keeping the finger row in the upper half of the slice.
        raw=np.load(objects/obj/'tri.npz')['tri'].reshape(-1,3)*1000
        basis=np.stack([outer,tan],1);xy=raw@basis;h=ConvexHull(xy);bound=xy[h.vertices]
        index=int(sys.argv[sys.argv.index('--side-edge')+1]);direction=unit(outer*np.cos(np.deg2rad(index))+tan*np.sin(np.deg2rad(index)))
        # Find the real perimeter at the new approach azimuth.
        cn=(xy.min(0)+xy.max(0))/2;dxy=basis.T@direction;dxy/=np.linalg.norm(dxy)
        eq=h.equations;tsurf=-(eq[:,:2]@cn+eq[:,2])/(eq[:,:2]@dxy+1e-12);use=(eq[:,:2]@dxy)>0
        midpoint=np.median(raw@normal);edge=basis@(cn+dxy*tsurf[use].min())+normal*midpoint
        outer=direction;tan=unit(np.cross(normal,outer))
        if tan@ev['tangent_local']<0:tan=-tan
    for flip in [1,-1]:
     for sign in [1,-1]:
      for off in ([-16,2,16] if '--side-edge' in sys.argv else [-12,6,20]):
       for depth in ([8,16,25] if "--side-edge" in sys.argv else ([18,29,37] if "--deep" in sys.argv else [7,14])):
        # Slide the contacts along the source perimeter, clamping each point to a real ray intersection.
        goals1=[]
        for j,shift in enumerate([0,-17,-3,12,25]):
            pt=edge+(off+shift*sign)*tan-(depth+(1 if j==0 else 0))*outer
            for nudge in range(19):
                q=pt-(nudge*2)*outer
                if sdf(q[None])[0]<-1:break
            goals1.append(face_at(geom,q,normal,flip if j==0 else -flip))
        targets=np.array(goals1);axis=normal*flip
        m,tr=register(np.vstack([seedpts,[0,0,0]]),np.vstack([targets,edge+outer*98+off*tan-axis*10]),np.array([3,2,2,1.6,.9,.8]))
        goals.append(targets);Mr.append(m);Tr.append(tr);signs.append(axis);ts.append(tan*sign);pars.append([flip,sign,off,depth])
    polishing='--polish' in sys.argv
    if polishing:
        loaded=np.load(out/'loaded'/obj/'candidates.npz')
        designs=[(i,shift,clear) for i in range(len(loaded['score'])) for shift in [0,5,11] for clear in [.8,1.5]]
        Mr=[];Tr=[];goals=[];signs=[];ts=[];pars=[];local_seeds=[]
        for i,shift,clear in designs:
            n=loaded['signs'][i];q=loaded['goals'][i].copy()
            inward=unit(-q.mean(0)+n*(q.mean(0)@n));q+=inward*shift
            q=np.stack([face_at(geom,pt,n,1 if j==0 else -1)+n*(1 if j==0 else -1)*clear for j,pt in enumerate(q)])
            Mr.append(loaded['wrist_R'][i]);Tr.append(loaded['wrist_mm'][i]+inward*shift);goals.append(q);signs.append(n);ts.append(unit(q[4]-q[1]));pars.append([i,shift,clear]);local_seeds.append(loaded['finger_R'][i])
    M=t(Mr);Tr=t(Tr);target=t(goals);B=len(goals);sign=t(signs);tangent=t(ts);worldrot=t(W[:3,:3]);worldpos=t(W[:3,3])
    mats=t(ori[js,:3,:3]);trans=t(ori[js,:3,3]);rest=t(prior['rest'][js,:3,:3]);Q=t(sk.coef)
    params=torch.zeros((B,5,3,3),device='cuda',requires_grad=True);rr=torch.zeros((B,3),device='cuda',requires_grad=True);tt=torch.zeros((B,3),device='cuda',requires_grad=True)
    if polishing:mats=t(local_seeds)
    init=t(base[sk.bones]);other=[sk.bones.tolist().index(n) for n in js.ravel() if n in sk.bones]
    def points():
        rel=mats@rot(params);cur=torch.eye(3,device='cuda').expand(B,5,3,3);p=torch.zeros((B,5,3),device='cuda');Rall={};pall={}
        for i in range(3):
            p=p+(cur@trans[:,i,:,None]).squeeze(-1);cur=cur@rel[:,:,i]
            for j in range(5):Rall[js[j,i]]=cur[:,j];pall[js[j,i]]=p[:,j]
        bone=torch.stack([torch.cat((Rall[n],pall[n][:,:,None]),-1) if n in Rall else init[j,:3].expand(B,3,4) for j,n in enumerate(sk.bones)],1)
        P=Q@bone.transpose(1,2).reshape(B,3,-1).transpose(1,2)*1000
        orient=rot(rr)@M;pos=Tr+tt*20
        return P@orient.transpose(1,2)+pos[:,None],orient,pos,rel
    # Cross-sections of the actual rigged finger skin, in anatomical order.
    restg=fk(prior['rest'][None],prior['parents'],np.eye(4))[0];restpts=sk.points(restg)
    sections=[]
    for j,ids in enumerate(sk.digit):
        forward=unit(restpts[sk.tip[j]].mean(0)-restg[js[j,0],:3,3]*1000)
        ordered=ids[np.argsort(restpts[ids]@forward)]
        sections.extend(np.array_split(ordered,8))
    width=max(map(len,sections))
    section_ids=torch.tensor(np.stack([np.resize(r,width) for r in sections]),device='cuda')
    pairs=[(a,b) for a in range(40) for b in range(a+1,40) if a//8!=b//8]
    ia,ib=torch.tensor(pairs,device='cuda').T
    timeline=np.linspace(start,len(orig['local'])-1,48).astype(int)
    gs=fk(orig['local'][timeline],prior['parents'],orig['world_transform']);sh,el,hand=[gs[:,names.index(side+'_'+n),:3,3]*1000 for n in ('Upperarm','Forearm','Hand')]
    sh=t(np.einsum('ni,nij->nj',sh-tf[timeline,:3,3]*1000,tf[timeline,:3,:3]));reach=t(np.linalg.norm(el-hand,axis=1)+np.linalg.norm(el-gs[:,names.index(side+'_Upperarm'),:3,3]*1000,axis=1))
    optim=torch.optim.Adam([params,rr,tt],lr=.025)
    for it in range(620):
        optim.zero_grad();V,ori1,tr1,rel=points();D=ds(V);SD=sf(V@t(support[:3,:3]).T+t(support[:3,3]*1000))
        loss=(65 if polishing else 40 if "--side-edge" in sys.argv else 10)*F.relu((.85 if polishing else .12)-D.min(1).values)**2+5*F.relu(.15-SD.min(1).values)**2
        sec=V[:,section_ids];cent=sec.mean(2);n=F.normalize(cent[:,ib]-cent[:,ia],dim=-1).detach()
        # Separating planes use the furthest real vertices on both cross-sections.
        low=(sec[:,ib]*n[:,:,None]).sum(-1).min(-1).values
        high=(sec[:,ia]*n[:,:,None]).sum(-1).max(-1).values
        overlap=F.relu(1.7+high-low)
        loss+=24*overlap.square().topk(6).values.mean(1)+22*F.relu((tr1[:,None]-sh).norm(dim=-1)-reach+1.0).square().max(1).values
        pcs=[]
        for j,ids in enumerate(pads):
            delta=V[:,ids]-target[:,j,None];dist=delta.norm(dim=-1);nearest=dist.topk(8,largest=False).indices
            part=torch.gather(delta,1,nearest[:,:,None].expand(-1,-1,3))
            # Penalize a missed pad more strongly in the surface-normal direction.
            norm=(part*sign[:,None]).sum(-1);surf=torch.gather(D[:,ids],1,nearest)
            loss=loss+([3,2.3,2.3,1.3,1][j])*(.20*(part**2).sum(-1).mean(1)+1.7*norm.square().mean(1)+1.3*(surf-.35).square().mean(1))
            pcs.append(V[:,ids].mean(1))
        for j in [1,2,3]:
            proj=((pcs[j+1]-pcs[j])*tangent).sum(-1);loss+=2*F.relu(12-proj)**2
        angle=torch.acos(((torch.diagonal(rest.transpose(-1,-2)@rel,dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-.999999,.999999))
        loss+= (7500 if polishing else 150)*F.relu(angle-t(np.deg2rad([101,101,83] if polishing else [89,89,89]))).square().sum((1,2))
        loss+=.10*(rr**2).sum(1)+2*params.square().sum((1,2,3))+12*params[:,:,:,0].square().sum((1,2))+4*params[:,:,1:,1].square().sum((1,2))
        loss+=.0008*(tr1-worldpos).square().sum(-1)+.05*(ori1-worldrot).square().sum((1,2))
        loss.mean().backward();optim.step()
        if it in [310,450,540]:
            for group in optim.param_groups:group['lr']*=.48
    V,A,p,L=points()
    d=(out/'polish' if polishing else out/('side'+str(index)) if '--side-edge' in sys.argv else (out/'deep' if '--deep' in sys.argv else out))/obj;d.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(d/'candidates.npz',wrist_R=A.detach().cpu(),wrist_mm=p.detach().cpu(),finger_R=L.detach().cpu(),score=loss.detach().cpu(),goals=goals,signs=signs,params=pars,ids=js,pads_ordered=True)
    print(obj,loss.min().item(),flush=True)
if __name__=='__main__':
    for e in cfg['events']:
        if ('--side-edge' not in sys.argv and '--polish' not in sys.argv) or e['object']=='bread_0':fit(e)
