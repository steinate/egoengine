"""Join the checked closed grasp to the velocity-matched opening at material release."""
from model import *
from accel import get
k='pour_water_right_arm';c=context_for(k);d=folder/'ordered_join'/k;z=dict(np.load(d/'worker.npz'));base=np.load(folder/'ordered_pour'/k/'worker.npz');e=c['e'];z['local'][:e]=base['local'][:e];np.savez_compressed(d/'worker.npz',**z);cfg=read(d/'config.json');cfg.update(worker_sha256=sha(d/'worker.npz'),release_frame=e,world_motion_after=get(c,z));(d/'config.json').write_text(json.dumps(cfg))
