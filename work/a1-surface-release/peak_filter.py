"""Restrict angular derivative damping to joints and times where the prior envelope was exceeded."""
from fit_surface import *
for k in jobs:
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    p=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';z=dict(np.load(p));x=z['local'].copy();base=np.load(m['worker'])['local'];sigma=read(root/'smoothing.json')['sigma']
    cfg=read(p.with_name('config.json')); js=[j for j,n in enumerate(names) if n[2:] in ('Upperarm','Forearm','Hand')];save={}
    for j in js:
        mats=x[:,j,:3,:3]
        def vel(M):return Rotation.from_matrix(M[1:]@M[:-1].swapaxes(1,2)).as_rotvec()*180/np.pi
        v=vel(mats);o=vel(base[:,j,:3,:3]);risk=np.zeros(len(x))
        for der,th in [(1,.55),(2,.22),(3,.25)]:
            a=np.linalg.norm(np.diff(v,n=der-1,axis=0),axis=1);b=np.linalg.norm(np.diff(o,n=der-1,axis=0),axis=1)
            risk[der:]=np.maximum(risk[der:],(a>max(th,np.percentile(b,98)*1.02)).astype(float))
        w=gaussian_filter1d(maximum_filter1d(risk,11),1.7)
        q=Rotation.from_matrix(mats).as_quat();q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1))[:,None]
        filt=Rotation.from_quat(gaussian_filter1d(q,sigma,axis=0,mode='nearest')).as_matrix();rot=Rotation.from_matrix(mats.swapaxes(1,2)@filt).as_rotvec()
        x[:,j,:3,:3]=mats@Rotation.from_rotvec(w[:,None]*rot).as_matrix();save[str(j)]=w
    write_task(row,p,cfg,z,x,base,[dict(sigma=sigma,method='joint derivative envelope')],save)
