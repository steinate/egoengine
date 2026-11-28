"""Regularize joint orientations in SO(3) and record the original and final dynamics."""
import hashlib,json,sys,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
root=Path(__file__).resolve().parent;run=root.parent
read=lambda f:json.loads(Path(f).read_text())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
h=np.load(run/'human41/output/worker-mocap-prior.npz');names=[j.split('/')[-1] for j in h['names']]
sets={part:[i for i,j in enumerate(names) if j[:2] in ('L_','R_') and (j[2:] in ('Clavicle','Upperarm','Forearm','Hand') if part=='arm' else j[2:-1] in ('Thumb','Index','Mid','Ring','Pinky') and j[-1] in '123')] for part in ['arm','digits']}
def dynamics(x):
    out={}
    for part,idx in sets.items():
        m=x[:,idx,:3,:3];v=Rotation.from_matrix((m[1:]@m[:-1].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(len(x)-1,len(idx),3)
        for dt in range(3):
            vals=np.linalg.norm(np.rad2deg(v),axis=-1)
            out[part+'_'+['velocity','acceleration','jerk'][dt]]=np.percentile(vals,[95,99,100]).round(4).tolist()
            v=np.diff(v,axis=0)
    return out
def process(row,geom=True):
    c=row['config'];k=row['key'];preset=root/'candidates'/k;dest=root/'smooth'/k;dest.mkdir(parents=True,exist_ok=True)
    cfg=read(preset/'config.json') if geom else json.loads(json.dumps(c))
    p=c['views']['front']['input']['worker'];source=preset/'worker.npz' if geom else Path(p)
    data=dict(np.load(source));baseline=np.load(p)['local'];x=data['local']
    for part,idx in sets.items():
        m=x[:,idx,:3,:3];q=Rotation.from_matrix(m.reshape(-1,3,3)).as_quat().reshape(len(m),len(idx),4)
        signs=np.where((q[1:]*q[:-1]).sum(2)<0,-1,1).cumprod(0);q[1:]*=signs[:,:,None]
        q=gaussian_filter1d(q,1.65 if part=='arm' else 1.2,axis=0,mode='nearest')
        x[:,idx,:3,:3]=Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(m.shape)
    np.savez_compressed(dest/'worker.npz',**data);hashout=sha(dest/'worker.npz')
    if 'refit' not in cfg:cfg['refit']={'baseline_sha256':sha(p),'baseline_worker':p}
    cfg['refit']['polish']={'source':str(source),'source_sha256':sha(source),'script_sha256':sha(__file__),'arm_sigma_frames':1.65,'finger_sigma_frames':1.2,'quantiles':[.95,.99,1.0],'units':'degrees per frame, frame squared or frame cubed','before':dynamics(baseline),'after':dynamics(x)}
    cfg['motion']=dict(file='worker.npz',sha256=hashout,source_sha256=sha(p))
    if geom:shutil.copy2(preset/'corrections.npz',dest/'corrections.npz')
    for v in (row['recorded_view'],'front'):
        d=dest/v;d.mkdir(exist_ok=True);info=cfg['views'][v];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=hashout)
        (d/'input.json').write_text(json.dumps(info['input']))
        shutil.copy2(run/'a1-camera-release/published'/k/v/'extrinsics.npz',d/'extrinsics.npz')
    tmp=dest/'config.tmp';tmp.write_text(json.dumps(cfg,ensure_ascii=False));tmp.replace(dest/'config.json')
if __name__=='__main__':
    rows=read(run/'a1-grasp-audit-1126/batch.json');targets=set(read(root/'target-keys.json'))
    for r in rows:
        k=r['key']
        if (root/'smooth'/k/'config.json').is_file():continue
        geom=k in targets
        if not geom or (root/'candidates'/k/'config.json').is_file():process(r,geom)
