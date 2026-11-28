"""Check posed forearm and hand against the native Worker torso envelope, independently of target contact."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from scipy import sparse
root=Path(__file__).resolve().parent;run=root.parent;sys.path.insert(0,str(run/'a1-slender-grip'));from audit import fk
prior=np.load(run/'human41/output/worker-mocap-prior.npz');names=[v.split('/')[-1] for v in prior['names']];body=run/'a1-body-contact';m=np.load(body/'shape.npz');levels,edges,chest=[m[k] for k in ('z','support','chest')]
axes=np.array([np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)])
models={s+part:sparse.load_npz(body/(s+part+'.npz')) for s in 'LR' for part in ['hand','forearm']}
for row in json.loads((root/'batch.json').read_text()):
 key=row['key'];out={};c=row['config'];p=Path(c['views'][row['recorded_view']]['input']['worker']);assert hashlib.sha256(p.read_bytes()).hexdigest()==c['motion']['sha256'];z=np.load(p);g=fk(z['local'],prior['parents'],z['world_transform']);j=names.index('Spine02')
 for k,M in models.items():
    depth=[]
    for f,G in enumerate(g):
        v=(M@G[:,:3,:].transpose(0,2,1).reshape(-1,3)-G[j,:3,3])@G[j,:3,:3]@chest.T
        near=(np.abs(v[:,0])<.30)&(np.abs(v[:,1])<.29)&(v[:,2]>=levels[0])&(v[:,2]<=levels[-1]);v=v[near]
        if not len(v):depth.append(0);continue
        t=((v[:,2]-levels[0])/(levels[1]-levels[0])).clip(0,len(levels)-1.000001);lo=t.astype(int);mix=(t-lo)[:,None]
        gaps=(1-mix)*edges[lo]+mix*edges[lo+1]-v[:,:2]@axes;depth.append(max(0,np.minimum.reduce([gaps.min(1),v[:,2]-levels[0],levels[-1]-v[:,2]]).max()*1000))
    d=np.array(depth);sp=np.flatnonzero(np.diff(np.r_[False,d>18,False]));out[k]=dict(peak=round(float(d.max()),2),frame=int(d.argmax()),ranges=[[int(a),int(b-1)] for a,b in zip(sp[::2],sp[1::2]) if b-a>=5])
 (root/'body').mkdir(exist_ok=True);(root/'body'/(key+'.json')).write_text(json.dumps(out))
