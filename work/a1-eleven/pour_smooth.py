"""Regularize the high frequency arm correction relative to its published parent."""
from fit_surface import *
def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input'];opt=read(root/'options.json')
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));side=cfg['interaction_windows'][0]['side']
    z=dict(np.load(src));x=z['local'].copy();baseline=np.load(run/opt['base'][k]/'smooth'/k/'worker.npz')['local']
    for d in ('Clavicle','Upperarm','Forearm','Hand'):
        j=names.index(side+'_'+d);B=baseline[:,j,:3,:3];v=Rotation.from_matrix(B.transpose(0,2,1)@x[:,j,:3,:3]).as_rotvec()
        x[:,j,:3,:3]=B@Rotation.from_rotvec(gaussian_filter1d(v,opt['sigma'],axis=0,mode='nearest')).as_matrix()
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[*cfg['refit']['contact_solver'],dict(source_relative_smoothing=opt,parent_sha256=sha(src))],{})
for k in jobs:solve(k)
