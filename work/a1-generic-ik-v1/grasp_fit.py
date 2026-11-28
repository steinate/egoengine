"""Native Worker contact-surface fit at the demonstrated robot contact region.
No per-episode pose overrides; batched wrist and anatomical finger parameters.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def fit(rig,sk,reference_local,reference_g,reference_object,H,field,center,Tcontact):
 import torch
 import torch.nn.functional as F
 from geometry import field_data,hits
 device='cuda' if torch.cuda.is_available() else 'cpu';dtype=torch.float32
 tt=lambda a:torch.as_tensor(a,device=device,dtype=dtype)
 names=[s.split('/')[-1] for s in rig['names']];ids=names.index;rest=rig['rest'];parents=rig['parents'];w=ids('L_Hand')
 fingers=[ids('L_'+d+str(j)) for d in ['Thumb','Index','Mid','Ring','Pinky'] for j in [1,2,3]]
 native=reference_local[fingers,:3,:3];rel=rest[fingers,:3,:3].transpose(0,2,1)@native
 thumb0=Rotation.from_matrix(rel[:3]).as_rotvec();flex0=-np.arctan2(-rel[3:,0,1],rel[3:,0,0]);flex0=np.maximum(flex0,0)
 # Find opposing material surfaces at the robot's demonstrated region.
 _,sdf=field_data(field);fieldz=np.load(field);thin=np.eye(3)[np.argmin(fieldz['hi']-fieldz['lo'])];up=thin*np.sign((Tcontact[:3,:3]@thin)[2])
 line=np.linspace(-80,80,1001);probe=center+line[:,None]*up;ds=sdf(probe);inside=np.flatnonzero(ds<0)
 if not len(inside):raise RuntimeError('Robot grasp region has no material along the pinch normal')
 targets=np.stack([probe[inside[-1]]+up*.5,probe[inside[0]]-up*.5])
 original=(sk.points(reference_g)-reference_object[:3,3]*1000)@reference_object[:3,:3];d=sdf(original);anchorids=[t[np.argsort(abs(d[t]))[:5]] for t in sk.tip[:2]];anchors=np.stack([original[t].mean(0) for t in anchorids]);pivot=anchors.mean(0);axis=anchors[1]-anchors[0];axis/=np.linalg.norm(axis)
 align=Rotation.align_vectors((-up)[None],axis[None])[0].as_matrix();N=16;initial=[]
 for angle in np.linspace(0,2*np.pi,N,endpoint=False):
  r=Rotation.from_rotvec(up*angle).as_matrix()@align;delta=np.eye(4);delta[:3,:3]=r;delta[:3,3]=(targets.mean(0)-r@pivot)*.001;initial.append(delta@H)
 initial=np.stack(initial);base=tt(initial);q=torch.zeros((N,6+9+12),device=device,dtype=dtype,requires_grad=True)
 with torch.no_grad():q[:,6:15]=tt(thumb0.reshape(-1));q[:,15:]=tt(flex0)
 I=torch.eye(3,device=device,dtype=dtype)
 def rv(v):
  x,y,z=v.unbind(-1);o=x*0;K=torch.stack([o,-z,y,z,o,-x,-y,x,o],-1).reshape(v.shape[:-1]+(3,3));a=torch.sqrt((v*v).sum(-1)+1e-12)
  return I+torch.sinc(a/torch.pi)[...,None,None]*K+.5*torch.sinc(a/(2*torch.pi))[...,None,None]**2*(K@K)
 relg=np.linalg.inv(reference_g[w])@reference_g
 def matrices():
  grip=torch.cat([tt(rest[fingers[:3],:3,:3])@rv(q[:,6:15].reshape(N,3,3)),tt(rest[fingers[3:],:3,:3])@rv(torch.stack([q[:,15:]*0,q[:,15:]*0,-q[:,15:]],-1))],1)
  Ht=torch.eye(4,device=device,dtype=dtype).repeat(N,1,1);Ht[:,:3,:3]=rv(q[:,3:6])@base[:,:3,:3];Ht[:,:3,3]=base[:,:3,3]+q[:,:3]*.001
  gs={w:Ht}
  for j,jid in enumerate(fingers):
   m=tt(rest[jid]).repeat(N,1,1);m[:,:3,:3]=grip[:,j];gs[jid]=gs[int(parents[jid])]@m
  for jid in sk.bones:
   if int(jid) not in gs:gs[int(jid)]=Ht@tt(relg[jid])
  g=torch.stack([gs[int(i)] for i in sk.bones],1);v=tt(sk.coef)@g[:,:,:3,:].transpose(2,3).reshape(N,-1,3)*1000
  return v,Ht,grip
 grid=tt(fieldz['dist'])[None,None];lo=tt(fieldz['lo']*1000);hi=tt(fieldz['hi']*1000)
 def distance(v):
  xyz=2*(v-lo)/(hi-lo)-1;clamp=xyz.clamp(-1,1)
  d=F.grid_sample(grid.expand(N,-1,-1,-1,-1),clamp[:,:,None,None],align_corners=True,padding_mode='border').reshape(N,-1)*1000
  return d+torch.linalg.vector_norm((xyz-clamp)*(hi-lo)/2,dim=-1)
 maxflex=tt(np.deg2rad(np.array([[68,85,65],[80,85,65],[84,85,65],[91,85,65]]).ravel()));cone=tt(np.deg2rad([68,55,65]));target=tt(targets)
 opt=torch.optim.Adam([q],lr=.008)
 for step in range(1800):
  opt.zero_grad();v,ht,gr=matrices();d=distance(v);pen=torch.relu(.3-d);loss=pen.topk(48,dim=1).values.square().mean(1)*5+pen.amax(1).square()*5
  for j in [0,1]:
   dist=torch.linalg.vector_norm(v[:,sk.tip[j]]-target[j],dim=-1);loss+=dist.topk(8,largest=False,dim=1).values.square().mean(1)*3
  # Keep the wrist on the robot side of the demonstrated contact; not beyond it.
  wristworld=ht[:,:3,3]@tt(Tcontact[:3,:3]).T+tt(Tcontact[:3,3]);centerworld=tt(Tcontact[:3,:3]@(center*.001)+Tcontact[:3,3])
  loss+=torch.relu((wristworld[:,1]-centerworld[1]+.035)*1000).square()*1.5
  flex=q[:,15:].reshape(N,4,3);loss+=torch.relu(abs(flex.diff(dim=1))-.25).square().mean((1,2))*20
  loss+=(q[:,6:15]-tt(thumb0.reshape(-1))).square().mean(1)*.15+q[:,3:6].square().mean(1)*.1
  loss.mean().backward();opt.step()
  with torch.no_grad():
   q[:,:3].clamp_(-45,45);q[:,3:6].clamp_(-.8,.8);q[:,15:]=torch.maximum(torch.zeros_like(q[:,15:]),torch.minimum(q[:,15:],maxflex));thumb=q[:,6:15].reshape(N,3,3);norm=torch.linalg.vector_norm(thumb,dim=-1);thumb.mul_(torch.clamp(cone/norm.clamp_min(1e-8),max=1)[:,:,None])
  if step in [1200,1600]:
   for group in opt.param_groups:group['lr']*=.3
 v,ht,gr=matrices();v=v.detach().cpu().numpy();ht=ht.detach().cpu().numpy();gr=gr.detach().cpu().numpy();result=[];diagnostics=[]
 for i in range(N):
  ds=sdf(v[i]);gaps=[float(np.sort(np.linalg.norm(v[i,t]-targets[j],axis=1))[:8].mean()) for j,t in enumerate(sk.tip[:2])];depth=float(max(0,-ds.min()));cross=sum(hits(v[i,a],v[i,b]) for j,a in enumerate(sk.faces) for b in sk.faces[j+1:]);row={'seed':i,'depth_mm':depth,'target_patch_gap_mm':gaps,'crossings':cross}
  diagnostics.append(row)
  if depth<=4 and max(gaps)<=6 and cross==0:result.append({'H':ht[i],'grip':gr[i],'diagnostic':row})
 print('STATIC_GRASP',diagnostics,flush=True)
 return result,diagnostics
