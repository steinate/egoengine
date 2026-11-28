"""Retain the measured knob torque while easing out of penetrating approach and release poses."""
from lock import *
from passive_probe import export
k='rotate_the_left_hearth_right_arm_clockwise';wr=names.index('R_Hand')
for donor in ('knob-0.57-0.0','knob-0.63-0.0'):
    source=folder/donor/k;z=dict(np.load(source/'worker.npz'));ref=dict(np.load(folder/'locked'/k/'worker.npz'))
    bad=read(folder/'gates'/donor/(k+'.json'))['events'][0]['penetration']
    ga=fk(z['local'],prior['parents'],z['world_transform']);gb=fk(ref['local'],prior['parents'],ref['world_transform']);A=ga[:,wr];B=gb[:,wr]
    n=len(A);ts=np.arange(n)
    for extra in (2,6,12):
        weight=np.zeros(n)
        for a,b in bad:
            distance=np.maximum(a-ts,np.maximum(0,ts-b))
            weight=np.maximum(weight,1-ease((distance-extra)/9))
        W=A.copy();W[:,:3,:3]=A[:,:3,:3]@R.from_rotvec(R.from_matrix(A[:,:3,:3].transpose(0,2,1)@B[:,:3,:3]).as_rotvec()*weight[:,None]).as_matrix()
        W[:,:3,3]+=(B[:,:3,3]-A[:,:3,3])*weight[:,None]
        x=z['local'].copy();realize(x,ga,'R',W)
        lab=donor+'-clear'+str(extra);out=folder/lab/k;out.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(key=k,worker_sha256=sha(out/'worker.npz'),source=donor,clearance_intervals=bad,extra=extra,weight=weight.tolist(),solver_sha256=sha(__file__))))
        os.environ.update(GRIP_MOTION=str(out/'worker.npz'),GRIP_OUTPUT=str(folder/'force_trials'/lab),GRIP_VARIANT=lab);export(k,'knob')
