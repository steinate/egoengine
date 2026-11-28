"""Run the same free kettle and hand servo with feed-forward forces applied exclusively to the hand."""
from pathlib import Path
import hashlib,sys,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'a1-basic-review/quality'))
from dynamic_passive import simulate
d=Path(sys.argv[1]);z=dict(np.load(d/'probe.npz'));f=dict(np.load(d/'forces.npz'));sha=hashlib.sha256((d/'worker.npz').read_bytes()).hexdigest();assert str(f.pop('worker_sha256'))==sha
n=int(f.pop('frames'));solved=int(f.pop('solved'));cfg=z|{'preload_'+k:val for k,val in f.items()};result=simulate(cfg,mu=.6,stage='hold')
(d/'pressure.json').write_text(json.dumps(dict(worker_sha256=sha,frames=n,feasible=solved,hand=result,description='Hand-only feed-forward squeeze and gravity compensation, fixed 8N maximum actuator force per segment; no object actuator.'),indent=2))
