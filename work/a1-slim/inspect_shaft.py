from pathlib import Path
import sys,json,numpy as np
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/'a1-joint-replan/code'))
from joints import Rig
from contact import skin_points
def inspect(k):
 base=R/'a1-joint-replan/final'/k; c=json.loads((base/'verify.json').read_text())['contacts'][0]; dr=R/'a1-hoi-quality'/k/'objects'/c['object'];field=np.load(dr/'field.npz');T=field['T'];pts=np.unique(np.load(dr/'tri.npz')['tri'].reshape(-1,3),axis=0); d=np.load(base/'worker.npz');h=Rig(R);glob=h.fk(d['local'],d['world_transform']);b,e=c['begin'],c['end'];side=c['side'];f=skin_points(R,side,glob[b:e]);a=np.linalg.inv(T[b:e]);p=f@a[:,:3,:3].transpose(0,2,1)+a[:,None,:3,3];print(k, 'hold',b,e,'T0',np.round(T[b,:3,:3],2),'range',np.round([pts.min(0),pts.max(0)],3),'tips',np.round(np.median(p,axis=0),3)); center=p[:,0].mean(0);near=pts[np.linalg.norm(pts-center,axis=1)<.060];print('near',len(near),'axis',np.linalg.svd(near-near.mean(0),full_matrices=False)[2][0] if len(near) else None)
 for j in range(3):
  if pts[:,j].ptp()<.07:continue
  for i in np.linspace(pts[:,j].min(),pts[:,j].max(),9):
   sub=pts[abs(pts[:,j]-i)<.006]; 
   if len(sub):print(j,round(i,3),len(sub),np.round(np.median(sub,0),3),np.round(sub.ptp(0),3))
if __name__=='__main__':
 for p in sorted((R/'a1-joint-replan/final').glob('insert_the_*')):inspect(p.name)
