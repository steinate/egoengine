from pathlib import Path
import numpy as np,json
for k in ['fold_short_shirts','fold_short_pants']:
 print(k)
 for p in sorted(Path('.').glob('*/tasks/'+k+'/visibility.npz')):
    x=np.load(p)['pixels'];q=p.with_name('fold-contact.json');c=json.loads(q.read_text()) if q.exists() else {};frac=np.divide(x[:,1],np.maximum(1,x[:,0]));idx=x[:,1].argmin()
    print(p.parts[0],int(x[:,1].min()),int(idx),round(float(frac.min()),3),int((x[:,1]<120).sum()),round(c.get('table_mm',-999),1),c.get('wrist_deg'),[e['opposed'] for e in c.get('events',[])])
