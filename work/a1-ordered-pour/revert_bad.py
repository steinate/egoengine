"""Fade back to an already feasible pose near frames flagged by the independent checker."""
import sys
jobs=sys.argv[1:]
from plan import *
from scipy.ndimage import distance_transform_edt
for k in jobs:
    c=context_for(k);d=folder/V/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));orig=np.load(folder/'ordered_pour'/k/'worker.npz')['local'];x=z['local'];audit=read(folder/'ordered_glide'/(k+'.json'));miss=audit['events'][0]['missing_opposition'];mask=np.ones(len(x));mask[miss]=0;alpha=ease((distance_transform_edt(mask)-3)/7);ix=np.where(alpha<1)[0]
    for j in [names.index(c['s']+'_'+bn) for bn in ['Upperarm','Forearm','Hand']]:x[ix,j,:3,:3]=mix(orig[ix,j,:3,:3],x[ix,j,:3,:3],alpha[ix])
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg['worker_sha256']=sha(d/'worker.npz');cfg['contact_recovery_frames']=miss;(d/'config.json').write_text(json.dumps(cfg))
