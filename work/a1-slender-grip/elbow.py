"""Use arm redundancy to lower the elbow while preserving the verified object-relative grip."""
from pathlib import Path
import json,sys,os,hashlib
import numpy as np
import torch
root=Path(__file__).resolve().parent;run=root.parent;key='store_the_toothbrushes_part2'
sys.argv=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=4']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True})
sys.path[:0]=[str(run/p) for p in ('a1-hoi-quality','a1-articulation','a1-layout','a1-worker-five')]
from quality import ArmSkin,Human,tensor,ARM_LOW,ARM_HIGH
sys.path.insert(0,str(root))
from audit import fk,Skin,audit
h=Human();prior=np.load(run/'human41/output/worker-mocap-prior.npz')
p=root/'final'/key;d=dict(np.load(p/'worker.npz'));l=d['local'];w=d['world_transform'];g=fk(l,h.parents,w)
cfg=json.loads((p/'config.json').read_text());report={}
for ev in cfg['events']:
 row=ev['source'];b,e=row['start'],row['stop'];side=row['side'];a=ArmSkin(h,side,l,w,False);q=a.params().detach();js=a.js[:4]
 fi=np.arange(max(0,b-20),min(len(l),e+20));n=len(fi)
 q=q[fi];orig=q[:,:9];x=torch.nn.Parameter(orig.clone());limit=tensor(ARM_HIGH);low=tensor(ARM_LOW)
 par=tensor(g[fi,h.parents[js[0]]]);target=tensor(g[fi,js[3]]);loc=tensor(l[fi[:,None],js,:3,3]);offset=tensor(l[fi[:,None],js,:3,:3])@a.rotations(q)[:,:4].transpose(-1,-2);before=tensor(g[fi,js[2],2,3]-g[fi,js[1],2,3])
 opt=torch.optim.Adam([x],lr=.009)
 def forward():
    mats=offset@a.rotations(torch.cat((x,q[:,9:]),1))[:,:4];p=par[:,:3,3];r=par[:,:3,:3];positions=[]
    for j in range(4):
        p=p+(r@loc[:,j,:,None]).squeeze(-1);r=r@mats[:,j];positions.append(p)
    return p,r,positions,mats
 for it in range(950):
    opt.zero_grad();pos,r,pts,mats=forward()
    dpos=((pos-target[:,:3,3])*1000).square().sum(1)
    dr=((r-target[:,:3,:3])*75).square().sum((1,2))
    height=(pts[2][:,2]-pts[1][:,2]+.09).relu()*1000
    speed=x[:,6:9].diff(dim=0).norm(dim=1)
    weight=.15 if it<500 else .025 if it<780 else .004
    loss=(dpos+dr).mean()+.14*(dpos+dr).max()+weight*height.square().mean()+1.*(x-orig).square().mean()+200*x.diff(dim=0).square().mean()+15000*(speed-.08).relu().square().mean()
    loss.backward();opt.step()
    with torch.no_grad():x.clamp_(low,limit)
    if it in (550,780,895):
      for group in opt.param_groups:group['lr']*=.5
 with torch.no_grad():
    gain=np.minimum((fi-b+20)/20,(e-1+20-fi)/20).clip(0,1);gain=gain**3*(10-15*gain+6*gain*gain)
    x.copy_(orig+(x-orig)*tensor(gain)[:,None]);pos,r,pts,mats=forward()
    l[fi[:,None],js,:3,:3]=mats.cpu().numpy()
    after=(pts[2][:,2]-pts[1][:,2]).detach().cpu().numpy()
    report[side]=[float(np.percentile(before.cpu().numpy(),95)),float(np.percentile(after,95)),float((pos-target[:,:3,3]).norm(dim=1).max().cpu())]
 print(side,report[side],flush=True)
gg=fk(l,h.parents,w)
for ev in cfg['events']:
 row=ev['source'];side=row['side'];sk=Skin(root/f'skin-{side}.npz',prior,side);field=run/'a1-hoi-quality'/key/'objects'/row['object']/'field.npz'
 ev['after']=audit(gg,sk,field,row['start'],row['stop'],1);print(side,ev['after'],flush=True)
out=root/'lowered'/key;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**d);cfg.update(worker=hashlib.sha256((out/'worker.npz').read_bytes()).hexdigest(),elbow_height_check=report,elbow_solver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(out/'config.json').write_text(json.dumps(cfg));sys.stdout.flush();os._exit(0)
