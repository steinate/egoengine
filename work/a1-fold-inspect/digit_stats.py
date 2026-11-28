import numpy as np,json
from pathlib import Path
for k in ('fold_short_shirts','fold_short_pants'):
 print(k)
 for p in sorted(Path('.').glob('*/tasks/'+k+'/visibility-sparse.npz')):
    d=np.load(p);t=d['frames'];x=d['pixels'];i=(t>=816)&(t<=965);f=x[:,9]+x[:,10];q=p.with_name('fold-contact.json');c=json.loads(q.read_text()) if q.exists() else {}
    print(p.parts[0], 'full',int(x[:,1].min()),'digits/high',int(f[i].min()),int(np.median(f[i])), 'all',int(f.min()),'mid-hand',int(x[i,1].min()),'table',round(c.get('table_mm',-999),1),'speed',c.get('wrist_deg',[]))
