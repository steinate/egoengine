"""Smooth arm motion at acquisition and distribute the elbow bend without shifting a held wrist."""
from replay import *
from scipy.ndimage import gaussian_filter1d
from accept import check
outvar='slice_settled'
def run_fit():
    p=folder/'slice_distal'/k;d=folder/outvar/k;d.mkdir(exist_ok=True,parents=True)
    data=dict(np.load(p/'worker.npz'));x=data['local'].copy();cfg=read(p/'config.json')
    for ev in cfg['slice_pinch']['events']:
        s=ev['side'];b=ev['contact_frame'];ids=[names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]
        orig=x.copy();gs=fk(x,prior['parents'],world);W=gs[:,ids[-1]].copy()
        # Filter the approach world-space wrist, fading to the measured material constraint before pickup.
        sm=np.ones(len(x))*ease((grid-b+74)/20);pre=sm*(1-ease((grid-b+12)/11))
        des=W.copy();des[:,:3,:3]=mix(W[:,:3,:3],average_rotation(W[:,:3,:3],3.4),pre)
        des[:,:3,3]+=pre[:,None]*(gaussian_filter1d(W[:,:3,3],3.4,axis=0,mode='nearest')-W[:,:3,3])
        for j in ids:x[:,j,:3,:3]=mix(x[:,j,:3,:3],average_rotation(x[:,j,:3,:3],4),sm)
        ref=fk(x,prior['parents'],world);realize(x,ref,s,des)
        ev['after']=metrics(x,s,b)
    np.savez_compressed(d/'worker.npz',**dict(data,local=x));cfg.update(worker_sha256=sha(d/'worker.npz'),temporal_parent_sha=sha(p/'worker.npz'),temporal_solver_sha=sha(__file__));(d/'config.json').write_text(json.dumps(cfg))
if __name__=='__main__':run_fit()
