"""Realize a physics-screened segment path on bounded Worker joints and re-export it."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from part_grasp import CASES
from quality import Human, ArmSkin, tensor, project_params, read, write, HERE
from cup_search import export_probe


def fit(case, parent, target_file, out):
    key, name, prior = CASES[case]
    dr=HERE/key
    seed=dict(np.load(parent/'worker.npz'))
    probe=dict(np.load(parent/'probe.npz'))
    goal=dict(np.load(target_file))
    source=dict(np.load(dr/'worker.npz'))
    assert np.array_equal(probe['T'],goal['T'])
    h=Human()
    arm=ArmSkin(h,'L',seed['local'],seed['world_transform'],True)
    # Match rigid moment arms on each phalanx as well as its centre. Targets move
    # the hand only. All other Worker bones and all recorded scene states are retained.
    qs=project_params(arm.params())
    q=qs.clone().requires_grad_()
    coeff=[]; pts=[]; importance=[]
    for idx in arm.js[3:]:
        bone=h.short[idx]
        ids=np.flatnonzero(arm.dom[:arm.count]==idx)
        v0,_=arm.vertices(slice(0,1),coef=arm.coeff[:,ids])
        v0=v0[0].cpu().numpy()
        cols=np.unique(np.r_[v0.argmin(0),v0.argmax(0)])
        c=arm.coeff[:,ids[cols]].contiguous()
        xyz=arm.vertices(coef=c)[0].cpu().numpy()
        old=probe['after_rot_'+bone]; dest=goal['after_rot_'+bone]
        x=(xyz-probe['after_pos_'+bone][:,None])@old@dest.transpose(0,2,1)+goal['after_pos_'+bone][:,None]
        x=gaussian_filter1d(x,.85,axis=0,mode='nearest')
        pts.append(tensor(x));coeff.append(c);importance.extend([1.7 if bone.endswith('3') else 1]*len(cols))
    c=torch.cat(coeff,1);targets=torch.cat(pts,1);weights=tensor(importance)
    orig=ArmSkin(h,'L',source['local'],source['world_transform'],False)
    neutral=orig.params()
    b,e=int(probe['b']),int(probe['e'])
    opt=torch.optim.Adam([q],lr=.018)
    for it in range(850):
        if it in (460,670):opt.param_groups[0]['lr']*=.4
        p=project_params(q);v,g=arm.vertices(q=p,coef=c)
        err=(v-targets).square().sum(2)
        dq=torch.diff(p,dim=0);dd=torch.diff(dq,dim=0)
        loss=450*(err*weights).mean()+30*err.amax(1).mean()
        loss+=.003*(p[:,:9]-neutral[:,:9]).square().mean()+.0006*(p[:,9:]-qs[:,9:]).square().mean()
        loss+=.045*dq.square().mean()+.26*dd.square().mean()+2.5*torch.relu(dq.abs()-.13).square().mean()+3.5*torch.relu(dd.abs()-.045).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():q.copy_(project_params(q))
    out.mkdir(parents=True,exist_ok=True)
    data={**source,'local':source['local'].copy()}
    data['local'][:,arm.js,:3,:3]=arm.rotations(project_params(q.detach())).cpu().numpy()
    np.savez_compressed(out/'worker.npz',**data)
    export_probe(probe,h,data,None,out/'probe.npz')
    meta=read(parent/'fit.json')
    write(out/'fit.json',{**meta,'transfer_surface_error_p95_mm':float(torch.quantile(err.detach().sqrt(),.95)*1000),'transfer_input':str(target_file)})
    print(out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=CASES);p.add_argument('parent',type=Path);p.add_argument('target',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();fit(a.case,a.parent,a.target,a.output)
