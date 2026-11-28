from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parent;run=root.parent
rows=[]
for cfg in sorted((run/'a1-camera-release/published').glob('*/config.json')):
    d=json.loads(cfg.read_text());k=d['key']
    for ev in d.get('interaction_windows',[]):
        obj=ev.get('object');f=run/'a1-hoi-quality'/k/'objects'/str(obj)/'tri.npz'
        row=dict(task=k,side=ev.get('side'),object=obj,start=ev.get('begin',ev.get('start')),stop=ev.get('end',ev.get('end_exclusive')))
        if f.is_file():
            v=np.unique(np.load(f)['tri'].reshape(-1,3),axis=0)
            X=v-v.mean(0);basis=np.linalg.svd(X.T@X)[0];span=np.ptp(X@basis,axis=0)*1000
            row['pca_extent_mm']=span.round(1).tolist()
        rows.append(row)
(root/'inventory.json').write_text(json.dumps(rows,indent=1))
