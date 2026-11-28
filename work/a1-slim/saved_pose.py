"""Resolve a saved object-relative native hand template without an optimization search."""
from template import *
k=sys.argv[1];cfg_path=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'production/final'/k/'pinch.json';cfg=read(cfg_path);base,c,T,pts=geometry(k);h=Rig(RUN);src=dict(np.load(base/'worker.npz'));initial=dict(np.load(ROOT/'pinch/final'/k/'worker.npz'));tar=np.asarray(cfg['surface_targets_m'])
# The template fit uses its centroid. Roll-search poses optimize about the measured shaft centre.
center=tar.mean(0) if cfg.get('solver') in ('template.py','template2.py') and 'selection_solver' not in cfg else shaft(pts,tar[:,1].mean())[0]
d,score=carry(h,src,initial,T,np.array(cfg['canonical_hand_to_object']),np.array(cfg['native_finger_rotations']),cfg['side'],cfg['begin'],cfg['end_exclusive'],center,k)
dst=ROOT/'fitted/final'/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'pinch.json',cfg);print(k,score)
