"""Interpolate pose on SO(3) against the same episode's previous collision-free support."""
from fit_surface import *
for k in jobs:
    r=next(r for r in rows if r['key']==k);m=r['config']['views'][r['recorded_view']]['input']
    a=run/'a1-contact-refit-v31/smooth'/k/'worker.npz';b=run/'a1-contact-refit-v33/smooth'/k/'worker.npz'
    z=dict(np.load(b));x=z['local'].copy();A=np.load(a)['local'][:,:,:3,:3];B=x[:,:,:3,:3];N=len(x)
    conf=read(root/'blend.json');lo,hi=conf['ratio'];e=read(run/'a1-contact-refit-v33/result'/(k+'.json'))['events']
    mask=np.zeros(N)
    for ev in e:
        for u,v in ev['penetr']:mask[max(0,u-5):min(N,v+6)]=1
    w=lo+(hi-lo)*gaussian_filter1d(maximum_filter1d(mask,9),2.6)
    diff=Rotation.from_matrix((B.transpose(0,1,3,2)@A).reshape(-1,3,3)).as_rotvec().reshape(N,-1,3)
    x[:,:,:3,:3]=B@Rotation.from_rotvec((w[:,None,None]*diff).reshape(-1,3)).as_matrix().reshape(B.shape)
    write_task(r,b,read(b.with_name('config.json')),z,x,np.load(m['worker'])['local'],[{'alternate':str(a),'weight':conf['ratio']}],{'weight':w})
