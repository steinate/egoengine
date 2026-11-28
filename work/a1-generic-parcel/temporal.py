"""Bounded whole-sequence native-chain optimization; an optional slow body shift is shared by both arms."""
import numpy as np

def optimize(qs,desired,S,rest,e,w,contact):
 import torch
 import torch.nn.functional as F
 device='cuda' if torch.cuda.is_available() else 'cpu';dtype=torch.float64
 t=lambda x:torch.as_tensor(x,device=device,dtype=dtype)
 N=len(qs);axis=np.asarray(rest[w,:3,3]);axis=axis/np.linalg.norm(axis)
 def rotation(axis,angle):
  a=t(axis);K=torch.stack([torch.stack([a[0]*0,-a[2],a[1]]),torch.stack([a[2],a[0]*0,-a[0]]),torch.stack([-a[1],a[0],a[0]*0])]);I=torch.eye(3,device=device,dtype=dtype)
  return I+angle.sin()[:,None,None]*K+(1-angle.cos())[:,None,None]*(K@K)
 Q=t(qs).clone().requires_grad_();keys=torch.zeros((1,3,32),device=device,dtype=dtype,requires_grad=True)
 target=t(desired);S=t(S);restE=t(rest[e,:3,:3]);restW=t(rest[w,:3,:3]);pe=t(rest[e,:3,3]);pw=t(rest[w,:3,3]);baseline=t(qs)
 low=t(np.deg2rad([30,-50,-30,-15]));high=t(np.deg2rad([130,50,30,15]))
 def calc():
  EL=restE@rotation([1,0,0],Q[:,0])@rotation(axis,Q[:,1]);WR=restW@rotation([0,0,1],Q[:,2])@rotation([1,0,0],Q[:,3]);U=target[:,:3,:3]@WR.transpose(1,2)@EL.transpose(1,2)
  elbow=target[:,:3,3]-(U@EL@pw[:,None]).squeeze(-1);shoulder=elbow-(U@pe[:,None]).squeeze(-1)
  shift=F.interpolate(keys,size=N,mode='linear',align_corners=True)[0].T
  shift=shift*torch.clamp(.12/torch.linalg.vector_norm(shift,dim=1).clamp_min(1e-10),max=1)[:,None]
  return elbow,shoulder,shift
 opt=torch.optim.Adam([Q,keys],lr=.003)
 for iteration in range(2000):
  opt.zero_grad();el,sh,shift=calc();loss=((sh[contact:]-S-shift[contact:])*1000).square().mean()*40
  actual_el=el-sh+S+shift
  dv=actual_el[contact:].diff(dim=0)*1000;da=actual_el[contact:].diff(n=2,dim=0)*1000
  loss+=torch.relu((el[:,0]-sh[:,0]+.005)*1000).square().mean()*.5
  loss+=torch.relu(torch.linalg.vector_norm(dv,dim=1)-6).square().mean()*100+da.square().mean()*.5
  loss+=(Q[contact:]-baseline[contact:]).square().mean()*.2+Q[contact:].diff(dim=0).square().mean()*10
  loss+=(shift*1000).square().mean()*.012+torch.relu(torch.linalg.vector_norm(shift.diff(dim=0)*1000,dim=1)-.8).square().mean()*15
  loss+=(shift.diff(n=2,dim=0)*1000).square().mean()*4
  loss.backward();opt.step()
  with torch.no_grad():Q.copy_(torch.maximum(low,torch.minimum(high,Q)));keys.clamp_(-.12,.12);keys[:,1,:].clamp_(max=.03)
  if iteration in [1400,1800]:
   for group in opt.param_groups:group['lr']*=.3
 el,sh,shift=calc();print('SEQUENCE',device,'final_loss',float(loss.detach()),flush=True)
 return Q.detach().cpu().numpy(),shift.detach().cpu().numpy()
