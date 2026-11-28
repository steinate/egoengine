"""Regularize remaining high angular accelerations without moving the episode or the camera."""
from pathlib import Path
import numpy as np,shutil,json
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from polish import read,sha,sets,dynamics
root=Path(__file__).resolve().parent;run=root.parent;srcroot=run/'a1-contact-refit-v6'
def fit(r):
 k=r['key'];base=srcroot/'smooth'/k;cfg=read(base/'config.json');dst=root/'smooth'/k;dst.mkdir(parents=True,exist_ok=True);data=dict(np.load(base/'worker.npz'));x=data['local'];N=len(x)
 for part,idx in sets.items():
    m=x[:,idx,:3,:3];q=Rotation.from_matrix(m.reshape(-1,3,3)).as_quat().reshape(N,len(idx),4);q[1:]*=np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1).cumprod(0)[:,:,None]
    filt=gaussian_filter1d(q,3.4 if part=='arm' else 1.5,axis=0,mode='nearest')
    t=np.arange(N);gain=np.minimum(np.clip((t-53)/16,0,1),np.clip((220-t)/16,0,1)) if k=='heat_the_food_in_the_microwave' else np.ones(N)
    q=q+(filt-q)*gain[:,None,None];x[:,idx,:3,:3]=Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(m.shape)
 np.savez_compressed(dst/'worker.npz',**data);cfg['refit']['pass7']={'parent_sha256':cfg['motion']['sha256'],'sigma_frames':[3.4,1.5],'source':str(base/'worker.npz'),'sha256':sha(__file__)};cfg['motion']['sha256']=sha(dst/'worker.npz');cfg['refit']['polish']['after']=dynamics(x)
 for v in (r['recorded_view'],'front'):
    d=dst/v;d.mkdir(exist_ok=True);info=cfg['views'][v];info['input']=dict(info['input'],worker=str(dst/'worker.npz'),worker_sha256=cfg['motion']['sha256']);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(base/v/'extrinsics.npz',d/'extrinsics.npz')
 (dst/'config.json').write_text(json.dumps(cfg,ensure_ascii=False))
for r in read(run/'a1-grasp-audit-1126/batch.json'):
 if r['key'] in read(root/'keys.json'):fit(r)
