"""Fit a planted stance and bounded torso/arm rotations to both original object tracks."""
from pathlib import Path
import json,sys,os
import numpy as np
import torch
from torch.nn import functional as F
root=Path(__file__).resolve().parent
run=root.parent
key='store_the_toothbrushes_part2'
sys.argv=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=4']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True})
sys.path[:0]=[str(run/p) for p in ('a1-hoi-quality','a1-articulation','a1-layout','a1-worker-five')]
from quality import ArmSkin,Human,tensor,ARM_LOW,ARM_HIGH
from solve_hoi import rotation
sys.path.insert(0,str(root))
from audit import fk,Skin,audit
from scipy.spatial.transform import Rotation
import hashlib
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def gate(n,b,e,pad=22):
 x=np.minimum((np.arange(n)-b+pad)/pad,(e-1+pad-np.arange(n))/pad).clip(0,1)
 return x**3*(10-15*x+6*x*x)
h=Human();prior=np.load(run/'human41/output/worker-mocap-prior.npz')
pub=run/'a1-camera-release/published'/key
seed=dict(np.load(root/'opposed'/key/'worker.npz'));local=seed['local'];world=seed['world_transform'];n=len(local)
g=fk(local,prior['parents'],world)
cfg=read(root/'stable'/key/'config.json');events=cfg['events']
sp=h.idx('Spine01');state=[];angles=[];base={};max_gate=np.zeros(n)
for ev in events:
 r=ev['source'];b,e=r['start'],r['stop'];side=r['side'];field=run/'a1-hoi-quality'/key/'objects'/r['object']/'field.npz'
 T=np.load(field)['T'];a=ArmSkin(h,side,local,world,False);js=a.js[:4];q=a.params().detach()
 initdat=np.load(root/'bounded'/key/'worker.npz')['local'];ig=ArmSkin(h,side,initdat,world,False).params().detach()
 par=h.parents[js[0]]
 assert sp in h.parents.tolist()
 toshoulder=np.linalg.inv(g[:,sp])@g[:,par]
 donor=ev['transport']['anchor_frame_sequence'][0];goal=T@(np.linalg.inv(T[donor])@g[donor,js[-1]])
 gain=gate(n,b,e);max_gate=np.maximum(gain,max_gate)
 seed_arm=tensor(local[:,js,:3,:3]);correction=seed_arm@a.rotations(q)[:,:4].transpose(-1,-2)
 state.append((a,js,q,correction,tensor(toshoulder),tensor(goal),tensor(gain),b,e,side,donor))
 angles.append(torch.nn.Parameter(ig[:,:9].clone()))
lo=tensor(ARM_LOW);hi=tensor(ARM_HIGH);sg=tensor(max_gate)
torso=torch.nn.Parameter(torch.zeros((n,3),device='cuda'));foot=torch.nn.Parameter(tensor([0.,0.,0.]))
opt=torch.optim.Adam([*angles,torso,foot],lr=.012)
spglobal=tensor(g[:,sp]);tmax=tensor(np.deg2rad([10,23,10]));maxshift=tensor([.12,.12,.035])
for it in range(1050):
 opt.zero_grad();torso_rot=rotation(torso*sg[:,None]);R=spglobal[:,:3,:3]@torso_rot;p=spglobal[:,:3,3]+foot
 loss=2*(foot/maxshift).square().mean()+1.5*(torso/tmax).square().mean()+800*torso.diff(dim=0).square().mean()
 for (a,js,q,cor,rel,goal,gain,b,e,side,donor),param in zip(state,angles):
    mat=cor@a.rotations(torch.cat([param,q[:,9:]],1))[:,:4]
    rot=R@rel[:,:3,:3];pos=p+(R@rel[:,:3,3,None]).squeeze(-1)
    for i,j in enumerate(js):
        pos=pos+(rot@a.body[:,j,:3,3,None]).squeeze(-1);rot=rot@mat[:,i]
    err=((pos[b:e]-goal[b:e,:3,3])*1000).square().sum(1)
    re=((rot[b:e]-goal[b:e,:3,:3])*49).square().sum((1,2))
    loss=loss+err.mean()+re.mean()+.04*(err+re).max()
    speed=param[:,6:9].diff(dim=0).norm(dim=1)
    loss=loss+5000*param.diff(dim=0).square().mean()+15000*(speed-.075).relu().square().mean()+300*(speed-.095).relu().max().square()
    loss=loss+3*((param-q[:,:9]).square().mean())+18*((param-q[:,:9])*(1-gain[:,None])).square().mean()
 loss.backward();opt.step()
 with torch.no_grad():
    torso.clamp_(-tmax,tmax);foot.clamp_(-maxshift,maxshift)
    for param in angles:param.clamp_(lo,hi)
 if it in [550,800,970]:
    for group in opt.param_groups:group['lr']*=.5
with torch.no_grad():
 local[:,sp,:3,:3]=local[:,sp,:3,:3]@rotation(torso*sg[:,None]).cpu().numpy()
 # Translate the root joint once in its parent frame so both feet remain planted.
 local[:,0,:3,3]+=np.linalg.inv(world[:3,:3])@foot.detach().cpu().numpy()
 for (a,js,q,cor,rel,goal,gain,b,e,side,donor),param in zip(state,angles):
    params=q[:,:9]+(param-q[:,:9])*gain[:,None]
    local[:,js,:3,:3]=(cor@a.rotations(torch.cat([params,q[:,9:]],1))[:,:4]).cpu().numpy()
    fingers=a.js[4:]
    ref=local[donor,fingers,:3,:3].copy()
    old=local[:,fingers,:3,:3].copy();dr=old.transpose(0,1,3,2)@ref
    rv=Rotation.from_matrix(dr.reshape(-1,3,3)).as_rotvec().reshape(n,len(fingers),3)
    local[:,fingers,:3,:3]=old@Rotation.from_rotvec((rv*gain.cpu().numpy()[:,None,None]).reshape(-1,3)).as_matrix().reshape(dr.shape)
gg=fk(local,h.parents,world)
for ev in events:
 r=ev['source'];side=r['side'];sk=Skin(root/f'skin-{side}.npz',prior,side);field=run/'a1-hoi-quality'/key/'objects'/r['object']/'field.npz'
 ev['after']=audit(gg,sk,field,r['start'],r['stop'],1)
 print(side,ev['after'],flush=True)
out=root/'spine'/key;out.mkdir(exist_ok=True,parents=True)
np.savez_compressed(out/'worker.npz',**seed);cfg.update(worker=sha(out/'worker.npz'),stance_delta_world_m=foot.cpu().detach().numpy().tolist(),spine_solver=sha(Path(__file__)))
(out/'config.json').write_text(json.dumps(cfg));sys.stdout.flush();os._exit(0)
