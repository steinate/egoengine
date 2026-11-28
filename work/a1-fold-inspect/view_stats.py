"""Inspect table clearance and worst hand visibility when choosing a fold pose."""
from pathlib import Path
import numpy as np,json
for k in ['fold_short_shirts','fold_short_pants']:
 print(k)
 for f in sorted(Path('.').glob('T*/tasks/'+k)):
  q=f/'visibility.npz';sp=f/'visibility-sparse.npz'
  if f.parts[0] not in ('TE1','TE2','TE3','TE4','T5'):continue
  if not (q.exists() or sp.exists()):continue
  a=np.load(q if q.exists() else sp)['pixels'];s=a[:,1]/a[:,0].clip(1)
  c=f/'fold-contact.json';c=json.loads(c.read_text()) if c.exists() else {}
  print(f.parts[0],a[:,1].min(),(a[:,10]+a[:,9]).min(),np.quantile(s,[0,.1,.5]).round(2),round(c.get('table_mm',-99),2),c.get('events',[None])[-1],c.get('wrist_deg'))
