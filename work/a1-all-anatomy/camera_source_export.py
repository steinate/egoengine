import json,sys,hashlib,io,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');sys.path.insert(0,str(root/'a1-recorded-camera'))
import plan
plan.OUT=Path('/dev/shm/a1-cloth-review/raw-camera')
def probe(r):
 k=r['key']
 try:
  plan.task(r);q=plan.OUT/'tasks'/k
  z=np.load(q/'extrinsics.npz');s=json.loads((q/'input.json').read_text());return k,dict(source=s['camera_source'],parquet=s['parquet'],convention=s['convention'],digests={f:hashlib.sha256(np.ascontiguousarray(z[f],dtype='<f8').tobytes()).hexdigest() for f in z.files},crosscheck=s.get('crosscheck'))
 except Exception as e:return k,{'error':repr(e)}
rows=[r for r in plan.read(root/'a1-recorded-camera/tasks.json') if r.get('has_prior')]
out=dict(ThreadPoolExecutor(4).map(probe,rows));print(json.dumps(out))
