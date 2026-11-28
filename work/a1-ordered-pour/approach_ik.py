"""Jointly smooth approach velocities, open the fingers around the neck, and repel the skin from the full vessel."""
import sys
jobs=sys.argv[1:]
from plan import *
from fit_handle import torch,fn,t,rot
from accel import get
for k in jobs:
    c=context_for(k);d=folder/V/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'];s=c['s'];sk=c['sk'];js=c['js'];b=c['b'];f=np.arange(b-46,b+1);world=z['world_transform'];g=fk(x[f],prior['parents'],world);w=c['wr'];wm=np.linalg.solve(c['O'][f],g[:,w]);root=t((np.linalg.inv(g[:,w])[:,None]@g)[:,sk.bones,:3]);Q=t(wm[:,:3,:3]);P=t(wm[:,:3,3]*1000);base=t(x[f][:,js][...,:3,:3]);tr=t(x[f][:,js][...,:3,3]);co=t(sk.coef);F=c['F'];field=t(F['grid']*1000)[None,None];lo=t(F['lo']*1000);hi=t(F['hi']*1000);q=torch.zeros((len(f),5,3,3),device='cuda',requires_grad=True);dp=torch.zeros((len(f),3),device='cuda',requires_grad=True);wgt=t(ease(np.minimum(np.arange(len(f)),np.arange(len(f))[::-1])/4))
    def skin():
        rel=base@rot(q*wgt[:,None,None,None]);rot0=torch.eye(3,device='cuda').expand(len(f),5,3,3);p0=torch.zeros((len(f),5,3),device='cuda');bones={}
        for i in range(3):
            p0=p0+(rot0@tr[:,:,i,:,None]).squeeze(-1);rot0=rot0@rel[:,:,i]
            for j,chain in enumerate(js):bones[chain[i]]=torch.cat([rot0[:,j],p0[:,j,:,None]],-1)
        BM=torch.stack([bones[n] if n in bones else root[:,j] for j,n in enumerate(sk.bones)],1)
        return (co@BM.transpose(2,3).reshape(len(f),-1,3)*1000)@Q.transpose(-1,-2)+P[:,None]+dp[:,None]*wgt[:,None,None]*12,rel
    opt=torch.optim.Adam([q,dp],lr=.019);rest=t(prior['rest'][js,:3,:3]);cap=t(np.deg2rad([limits(names[j])[0]-.5 for j in js.ravel()]).reshape(5,3))
    for it in range(470):
        pts,rel=skin();uv=(pts-lo)/(hi-lo)*2-1;ds=fn.grid_sample(field,uv.clamp(-1,1)[None,None],align_corners=True,padding_mode='border')[0,0,0]+((uv-uv.clamp(-1,1))*(hi-lo)/2).norm(dim=-1)
        margin=(.9*wgt)[:,None];pen=fn.relu(margin-ds);err=100*pen.amax(1).square().mean()+30*pen.amax().square()
        ang=torch.acos(((torch.diagonal(rest.transpose(-1,-2)@rel,dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-.999999,.999999))
        err+=3*pts.diff(n=2,dim=0).square().mean()+.55*pts.diff(n=3,dim=0).square().mean()+14*q.square().mean()+5*dp.square().mean()+2.5*fn.relu(pts.diff(dim=0).norm(dim=-1)-13).square().mean()+15000*fn.relu(ang-cap).square().mean()
        opt.zero_grad();err.backward();opt.step()
        if it in [240,350,425]:opt.param_groups[0]['lr']*=.45
    pts,rel=skin();newg=g[:,w].copy();newg[:,:3,3]+=(c['O'][f,:3,:3]@((dp*wgt[:,None]*.012).detach().cpu().numpy())[:,:,None]).squeeze(-1)
    y=x[f].copy();realize(y,g,s,newg);y[:,js.ravel(),:3,:3]=rel.detach().cpu().numpy().reshape(len(f),15,3,3);x[f]=y
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg.update(worker_sha256=sha(d/'worker.npz'),approach_ik=dict(first=int(f[0]),last=b,metric='full exterior sections'),world_motion_after=get(c,dict(z,local=x)));(d/'config.json').write_text(json.dumps(cfg));print(k,cfg['world_motion_after']['Hand'],flush=True)
