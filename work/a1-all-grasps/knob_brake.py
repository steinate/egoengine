"""Reduce late tangential overtravel around the measured passive hinge axis."""
from lock import *
from passive_probe import export
k='rotate_the_left_hearth_right_arm_clockwise';v='knob-0.57-0.0-cad3.0';src=folder/v/k;z=dict(np.load(src/'worker.npz'));g=fk(z['local'],prior['parents'],z['world_transform']);w=names.index('R_Hand');W=g[:,w]
probe=np.load(folder/'passive'/k/'probe.npz');T=probe['T'][0];axis=T[:3,:3]@probe['axis'];pivot=T[:3,:3]@probe['origin']+T[:3,3];n=len(W);f=np.arange(n)
for onset in (167,184):
    for degree in (-1.5,-3.,-5.,-8.,1.5,3.):
        delta=degree*np.sign(probe['q'][-1]-probe['q'][0])*ease((f-onset)/(209-onset));Q=R.from_rotvec(np.deg2rad(delta)[:,None]*axis).as_matrix()
        new=W.copy();new[:,:3,:3]=Q@W[:,:3,:3];new[:,:3,3]=pivot+(Q@(W[:,:3,3]-pivot)[:,:,None])[:,:,0]
        x=z['local'].copy();realize(x,g,'R',new);lab=f'knob-brake-{onset}-{degree}';o=folder/lab/k;o.mkdir(exist_ok=True,parents=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x));(o/'config.json').write_text(json.dumps(dict(source=v,torque_adjustment_deg=degree,onset=onset,pivot=pivot.tolist(),axis=axis.tolist(),solver_sha256=sha(__file__),worker_sha256=sha(o/'worker.npz'))))
        os.environ.update(GRIP_MOTION=str(o/'worker.npz'),GRIP_OUTPUT=str(folder/'force_trials'/lab),GRIP_VARIANT=lab);export(k,'knob')
