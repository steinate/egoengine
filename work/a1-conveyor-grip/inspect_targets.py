from pathlib import Path
import sys,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'a1-slender-grip'))
from audit import Skin,field_data,fk
r=Path.home()/'Documents/Codex/artifacts';c=r/'a1-conveyor-grip';h=np.load(r/'a1-renderpeople-sample/prior.npz')
for dr in (c/'a1-hoi-quality').glob('*'):
 p=r/'a1-camera-release/release/final'/dr.name;z=np.load(p/'worker.npz');g=fk(z['local'],h['parents'],z['world_transform'])
 for ev in json.loads((p/'config.json').read_text())['interaction_windows']:
  o=ev['object'];s=ev['side'];d=dr/'objects'/o;t=np.load(d/'tri.npz')['tri']*1000
  vv=np.unique(t.reshape(-1,3),axis=0);Q=np.linalg.svd(np.cov(vv.T))[0];proj=vv@Q;ctr=((proj.min(0)+proj.max(0))/2)@Q.T;print(o,'size',np.ptp(proj,axis=0).round(1),'axes',Q.round(2),'center',ctr.round(1))
  sk=Skin(r/'a1-slender-grip/a1-slender-grip'/f'skin-{s}.npz',h,s);T,sd=field_data(d/'field.npz');start=ev['start']
  for f in np.unique(np.r_[start-30,start,np.arange(start+15,len(g),45),len(g)-1]):
   v=sk.points(g[f]);x=(v-T[f,:3,3]*1000)@T[f,:3,:3];a=(x-ctr)@Q;tip=[a[i].mean(0).round().astype(int).tolist() for i in sk.tip[:3]];ds=sd(x)
   print(f,'obj center',((ctr@T[f,:3,:3].T+T[f,:3,3]*1000)).round().astype(int),'tips',tip,'depth',round(-ds.min(),1),'z_axis',np.round((T[f,:3,:3]@Q)[2],1))
