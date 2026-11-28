"""Smooth native finger rotations while preserving wrist motion and the recorded frame clock."""
from fit_surface import *
for k in jobs:
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input'];opt=read(root/'options.json')
    p=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';z=dict(np.load(p));x=z['local'].copy();cfg=read(p.with_name('config.json'))
    ix=[j for j,name in enumerate(names) if name[0] in 'LR' and name[2:-1] in ('Index','Mid','Thumb','Ring','Pinky')]
    A=x[:,ix,:3,:3];q=Rotation.from_matrix(A.reshape(-1,3,3)).as_quat().reshape(len(x),len(ix),4)
    q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(-1)<0,-1.,1.),axis=0)[:,:,None]
    x[:,ix,:3,:3]=Rotation.from_quat(gaussian_filter1d(q,opt['sigma'],axis=0,mode='nearest').reshape(-1,4)).as_matrix().reshape(A.shape)
    write_task(row,p,cfg,z,x,np.load(m['worker'])['local'],[dict(finger_smoothing_sigma=opt['sigma'])],{'joints':np.array(ix)})
