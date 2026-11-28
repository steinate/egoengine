"""Sample actual native IK trajectories for the knob, evaluated on the undriven hinge."""
from lock import *
k='rotate_the_left_hearth_right_arm_clockwise';row=specs[k];s='R';p=folder/'locked'/k/'worker.npz';base=dict(np.load(p));target=np.load(run/'a1-hoi-refinement/three-task/knob/worker.npz')
assert np.array_equal(target['source_frame'],base['source_frame']);wr=names.index(s+'_Hand')
origg=fk(base['local'],prior['parents'],base['world_transform']);donor=fk(target['local'],prior['parents'],target['world_transform'])
a,b=row['windows'][0]['start'],row['windows'][0]['end_exclusive'];n=len(origg);t=np.arange(n);weight=ease((t-a+35)/35)*ease((b+29-t)/30)
idx=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
of=folder/'force_trials';of.mkdir(exist_ok=True)
from passive_probe import export
for w,shut in [(w,c) for w in (.57,.63,.67,.72,.76,.80) for c in (0.,.72,.84)]:
    x=base['local'].copy();W=origg[:,wr].copy()
    D=np.linalg.inv(W)@donor[:,wr];ww=w*weight
    W[:,:3,3]+=(W[:,:3,:3]@(D[:,:3,3]*ww[:,None])[:,:,None])[:,:,0];W[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(D[:,:3,:3]).as_rotvec()*ww[:,None]).as_matrix()
    realize(x,origg,s,W);fingers(x,idx,target['local'][:,idx,:3,:3],shut*weight)
    # Keep physical donor candidates as native poses even if independently rejected.
    label='knob-'+str(w)+'-'+str(shut);out=of/label;out.mkdir(exist_ok=True)
    np.savez_compressed(out/'worker.npz',**dict(base,local=x))
    (out/'config.json').write_text(json.dumps(dict(key=k,donor='three-task/knob',wrist_fraction=w,digit_fraction=shut,worker_sha256=sha(out/'worker.npz'),source_sha256=sha(p),solver_sha256=sha(__file__))))

    os.environ.update(GRIP_MOTION=str(out/'worker.npz'),GRIP_OUTPUT=str(out),GRIP_VARIANT=label)
    export(k,'knob')
