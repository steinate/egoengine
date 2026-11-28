"""Start the knob retarget from the previously load-tested native Worker pose."""
from lock import *
k='rotate_the_left_hearth_right_arm_clockwise';s='R';row=specs[k];orig=np.load(row['input']['worker'])
src=run/'a1-hoi-refinement/three-task/knob/worker.npz';old=np.load(src)
assert np.array_equal(old['source_frame'],orig['source_frame'])
x=orig['local'].copy();gg=fk(x,prior['parents'],orig['world_transform']);prev=fk(old['local'],prior['parents'],old['world_transform']);wr=names.index(s+'_Hand')
realize(x,gg,s,prev[:,wr])
idx=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
x[:,idx,:3,:3]=old['local'][:,idx,:3,:3]
# Only de-intersect the digits that collide, keeping the independently
# successful material wrist track. Check the resolved motion in physics again.
sk=skins[s]
for it in range(12):
    gg=fk(x,prior['parents'],orig['world_transform']);pair=[crossings(sk.points(G),sk,G,s) for G in gg]
    if not any(pair):break
    for digit in range(5):
        flags=np.array([any(str(digit) in p for p in pp) for pp in pair])
        if not flags.any():continue
        w=np.maximum(flags,gaussian_filter1d(maximum_filter1d(flags.astype(float),5),1.8))*(.08 if it<5 else .22)
        ids=idx[digit*3:digit*3+3];fingers(x,ids,prior['rest'][ids,:3,:3],w)
out=folder/'anchor'/k;out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out/'worker.npz',**dict(dict(orig),local=x));(out/'config.json').write_text(json.dumps(dict(source=row,physics_donor=str(src),donor_sha=sha(src),solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz')),ensure_ascii=False))
