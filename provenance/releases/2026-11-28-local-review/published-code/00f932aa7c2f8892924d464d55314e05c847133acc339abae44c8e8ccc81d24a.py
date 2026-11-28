"""Optimize actual skinned palm and pad patches, with a separating plane for finger sections."""
from pathlib import Path
import os,sys,numpy as np
sys.path.append(str(Path(__file__).resolve().parents[2]/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'))
import torch
from torch.nn import functional as fn
def rot(v):
    x,y,z=v.unbind(-1);o=x*0;K=torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(*x.shape,3,3);a=v.norm(dim=-1)[...,None,None]
    return torch.eye(3,device=v.device)+torch.sinc(a/np.pi)*K+.5*torch.sinc(a/(2*np.pi)).square()*(K@K)
def solve(file,side):
    d=np.load(file);dev='cuda';F=lambda x:torch.as_tensor(np.array(x),dtype=torch.float32,device=dev)
    idx=lambda x:torch.as_tensor(x,dtype=torch.long,device=dev)
    polish=len(sys.argv)>3
    N=24 if polish else 15;torch.manual_seed(37 if polish else 13)
    if polish:
        prior=np.load(Path(file).with_name('bank.npz'))['parameters']
        p0=F(prior[np.linspace(0,len(prior)-1,N,dtype=int)])
    else:p0=F(d['seeds']).repeat(5,1)
    p0[:,15:]+=torch.randn_like(p0[:,15:])*5;p0[:,3:6]+=torch.randn_like(p0[:,3:6])*.08
    scl=F([7]*3+[.15]*3+[.3]*9+[11]*12+[4]*4);v=torch.nn.Parameter(p0/scl)
    lo=F([-80]*3+[-1.5]*3+[-1.55]*9+[.12]*12+[-9.9]*4);hi=F([80]*3+[1.5]*3+[1.55]*9+[67.9,84.9,64.9,79.9,84.9,64.9,83.9,84.9,64.9,90.9,84.9,64.9]+[9.9]*4)
    caps=F(np.deg2rad([67.85,54.85,64.85]))[None,:,None];base=F(d['rest']);station=F(d['station']);co=F(d['coef']);w0=F(d['pose']);side_sign=1 if side=='right' else -1
    bones=d['bones'].tolist();ids=d['ids'];grp=idx(d['groups']);area_idx=idx(d['chains']);vol=F(d['grid'])[None,None];low=F(d['lo']*1000);high=F(d['hi']*1000)
    pts=F(d['points']);anchors=F(d['anchors']);ax=F(d['normal']@d['inward']);sign=float(d['sign']);target_z=F(d['center'][2]+sign*np.array([19,6,-7,-20]));stages=[]
    if polish:
        pivot0=(F(d['center'])*.001-w0[:3,3]-p0[:,:3]*.001)[:,None,:]@rot(p0[:,3:6])
        q0=rot(p0[:,3:6]).detach().clone();pivot0=pivot0.squeeze(1)
    def pose():
        p=v*scl;th=p[:,6:15].reshape(-1,3,3);th=th*(caps/th.norm(dim=-1,keepdim=True).clamp(min=1e-7)).clamp(max=1)
        bend=p[:,15:27].reshape(-1,4,3)*np.pi/180;sw=p[:,27:]*np.pi/180;unitz=F([0,0,side_sign]);unitx=F([1,0,0])
        long=rot(bend[...,None]*unitz);long=torch.cat([(rot(sw[...,None]*unitx)@long[:,:,0])[:,:,None],long[:,:,1:]],2);rel=base[None,:,:,:3,:3]@torch.cat([rot(th)[:,None],long],1)
        Q=torch.eye(3,device=dev).expand(N,5,3,3);pos=torch.zeros((N,5,3),device=dev);updated={}
        for j in range(3):
            pos=pos+(Q@base[:,j,:3,3,None]).squeeze(-1);Q=Q@rel[:,:,j]
            for i in range(5):updated[ids[i,j]]=torch.cat([Q[:,i],pos[:,i,:,None]],-1)
        bm=torch.stack([updated[b] if b in updated else station[i,:3].expand(N,3,4) for i,b in enumerate(bones)],1)
        Q=rot(p[:,3:6])@w0[:3,:3];pos=w0[:3,3]+p[:,:3]*.001
        if polish:pos=pos-((rot(p[:,3:6])-q0)@pivot0[:,:,None]).squeeze(-1)
        P=(co@bm.transpose(2,3).reshape(N,-1,3)*1000)@Q.transpose(1,2)+pos[:,None]*1000
        return P,Q,pos,rel
    ii,jj=np.array([(i,j) for i in range(40) for j in range(i+1,40) if i//8!=j//8]).T
    opt=torch.optim.Adam([v],lr=.032);labels=np.arange(6);nodes=torch.arange(N,device=dev)[:,None,None]
    for it in range(820 if polish else 600):
        P,Q,pos,rel=pose();uv=(P-low)/(high-low)*2-1;sd=fn.grid_sample(vol,uv.clamp(-1,1)[None,None],align_corners=True,padding_mode='border')[0,0,0]*1000+((uv-uv.clamp(-1,1))*(high-low)/2).norm(dim=-1)
        worst=fn.relu(-sd+.10);loss=53*worst.amax(1).square()+9*worst.square().topk(12).values.mean(1)
        section=P[:,area_idx];cen=section.mean(2)
        if it%5==0:
            with torch.no_grad():
                # Update closest contact patches on the two distinct handle faces.
                targets=[];chosen=[]
                for j in labels:
                    mask=ax<-.18 if j==0 else ax>.18 if j>=2 else torch.ones_like(ax,dtype=torch.bool)
                    if polish and j>=2:mask=mask&((pts[:,2]-target_z[j-2]).abs()<8)
                    pp=pts[mask];a=P[:,grp[j]];dist=torch.cdist(a,pp[None].expand(N,-1,-1));dmin,ix=dist.min(2)
                    penalty=.13*(a[:,:,2]-(target_z[j-2] if j>=2 else anchors[j,2])).abs()+.035*(a-anchors[j]).norm(dim=-1)
                    ind=(dmin+penalty).topk(10 if j==0 else 6,largest=False).indices
                    chosen.append(grp[j][ind]);targets.append(pp[torch.gather(ix,1,ind)])
                direction=fn.normalize(cen[:,jj]-cen[:,ii],dim=-1)
                g2=(section[:,jj]*direction[:,:,None]).sum(-1).amin(2)-(section[:,ii]*direction[:,:,None]).sum(-1).amax(2)
                near=g2.topk(32,largest=False).indices
                ia=idx(ii)[near];ib=idx(jj)[near];direction=fn.normalize(cen[torch.arange(N,device=dev)[:,None],ib]-cen[torch.arange(N,device=dev)[:,None],ia],dim=-1)
        for j in labels:
            ind=chosen[j];patch=P[torch.arange(N,device=dev)[:,None],ind];delta=patch-targets[j];D=sd.gather(1,ind)
            weight=(21 if j==0 else 8 if j==1 else 10) if polish else (7 if j==0 else 3 if j==1 else 4)
            loss+=weight*(delta.square().sum(2).mean(1)+.6*(D-.38).square().mean(1))
            loss+=(.14*(patch[:,:,2].mean(1)-target_z[j-2]).square() if j>=2 else .05*(patch.mean(1)-anchors[j]).square().sum(1))
        ix=torch.arange(N,device=dev)[:,None];gap=(section[ix,ib]*direction[:,:,None]).sum(-1).amin(2)-(section[ix,ia]*direction[:,:,None]).sum(-1).amax(2)
        coll=fn.relu(1.3-gap);loss+=(F(np.resize([20,40,65,100],N)) if polish else 115)*coll.square().amax(1)+(8 if polish else 38)*coll.square().mean(1)
        heights=P[:,grp[2:]].mean(2)[:,:,2];loss+=7*fn.relu(8.8-sign*(heights[:,:-1]-heights[:,1:])).square().sum(1)
        loss+=(.03 if polish else .22)*(v-p0/scl).square().sum(1)
        opt.zero_grad();loss.mean().backward();opt.step()
        with torch.no_grad():v.copy_((v*scl).clamp(lo,hi)/scl)
        if it in ((380,595,710) if polish else (240,405,510)):opt.param_groups[0]['lr']*=.50
        if it in ((379,594,819) if polish else (300,450,599)):
            with torch.no_grad():
                P,Q,pos,rel=pose()
                stages.append([a.detach().cpu().numpy().copy() for a in (Q,pos,rel,v*scl)])
    Q,pos,rel,par=[np.concatenate(o,axis=0) for o in zip(*stages)];M=np.broadcast_to(np.eye(4),(len(Q),4,4)).copy();M[:,:3,:3]=Q;M[:,:3,3]=pos
    np.savez_compressed(Path(file).with_name('polished.npz' if polish else 'bank.npz'),M=M,shape=rel,parameters=par)
if __name__=='__main__':solve(sys.argv[1],sys.argv[2])
