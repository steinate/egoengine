"""Project realized phalanges toward collision-distance witnesses and re-test the Worker rig."""
from pathlib import Path
import argparse
import numpy as np
import torch
from scipy.spatial import cKDTree
from quality import Human, ArmSkin, tensor, project_params, read, write
from cup_search import export_probe


def solve(folder, constraints, out):
    seed=dict(np.load(folder/'worker.npz'));z=dict(np.load(folder/'probe.npz'))
    c=dict(np.load(constraints));h=Human();a=ArmSkin(h,'L',seed['local'],seed['world_transform'],True)
    ref=project_params(a.params()).detach();q=ref.clone().requires_grad_()
    frame=(int(z['b'])+int(z['e']))//2;cols=[];perframe=[]
    for j,bone in enumerate(c['bones']):
        ids=np.flatnonzero(a.dom[:a.count]==h.idx(str(bone)))
        v=a.vertices(slice(frame,frame+1),coef=a.coeff[:,ids])[0][0].cpu().numpy()
        mat=(v-z['after_pos_'+bone][frame])@z['after_rot_'+bone][frame]
        closest=cKDTree(mat).query(c['material'][:,j])[1]
        cols.append(ids[closest])
    keys,imap=np.unique(np.stack(cols,1),return_inverse=True)
    imap=imap.reshape(len(ref),len(cols));ix=torch.as_tensor(imap,device=ref.device)
    fi=torch.arange(len(q),device=q.device)[:,None]
    coeff=a.coeff[:,keys].contiguous();v0=a.vertices(q=ref,coef=coeff)[0].detach();base=v0[fi,ix]
    dv=tensor(c['delta']);m=tensor(c['active']);normal=dv/dv.norm(dim=2,keepdim=True).clamp_min(1e-6)
    goal=base+dv
    opt=torch.optim.Adam([q],lr=.005)
    for it in range(360):
        if it in (200,295):opt.param_groups[0]['lr']*=.4
        pp=project_params(q);v=a.vertices(q=pp,coef=coeff)[0];x=v[fi,ix]
        # Resolve normal clearance while preserving tangential contact placement.
        gap=((goal-x)*normal).sum(2)
        loss=900*(m*gap.relu().square()).sum()/m.sum().clamp_min(1)
        loss+=35*(m[:,:,None]*(goal-x).square()).mean()+8*(v-v0).square().mean()
        dq=torch.diff(pp,dim=0);dd=torch.diff(dq,dim=0)
        loss+=.0008*(pp-ref).square().mean()+.04*dq.square().mean()+.25*dd.square().mean()+4*torch.relu(dd.abs()-.045).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():q.copy_(project_params(q))
    out.mkdir(exist_ok=True);data={**seed,'local':seed['local'].copy()}
    data['local'][:,a.js,:3,:3]=a.rotations(project_params(q.detach())).cpu().numpy()
    np.savez_compressed(out/'worker.npz',**data);export_probe(z,h,data,None,out/'probe.npz')
    write(out/'fit.json',{**read(folder/'fit.json'),'witness_file':str(constraints),'active_witnesses':int(m.sum())})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('constraints',type=Path);p.add_argument('out',type=Path)
    c=p.parse_args();solve(c.folder,c.constraints,c.out)
