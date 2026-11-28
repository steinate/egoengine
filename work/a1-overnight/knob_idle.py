"""Return the unloaded wrist to its collision-free rest path prior to reaching for the knob."""
from knob_seated import *
V='overnight_knob_idle'
def refine():
    k='rotate_the_right_hearth_right_arm_clockwise';v='overnight_knob_seated';src=worker_path(k,v);z=dict(np.load(src));z0=np.load(worker_path(k,'overnight_knob_wrench'));x=z['local'].copy();s='R';ids=[names.index(s+'_'+j) for j in ('Upperarm','Forearm','Hand')];m=ease((np.arange(len(x))-52)/32)
    seed=x[:,ids,:3,:3].copy();rest=z0['local'][:,ids,:3,:3];rv=R.from_matrix((rest.transpose(0,1,3,2)@seed).reshape(-1,3,3)).as_rotvec().reshape(len(x),len(ids),3);x[:,ids,:3,:3]=rest@R.from_rotvec((rv*m[:,None,None]).reshape(-1,3)).as_matrix().reshape(seed.shape);out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(key=k,parent=v,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),rest_parent='overnight_knob_wrench',rest_sha256=sha(worker_path(k,'overnight_knob_wrench')),windows=[52,84])))
    evaluate(k,V);assess((V,k));q=summarize(k,V);q2=measure(k,V)['trials']['1000-0.65-hand1'];print(q['geometry_reasons'],q['world_accel_p99'],q2)
    if not q['geometry_reasons'] and q2['passed']:
        sys.path.insert(0,str(HERE));from render_queue import render
        render(k,V)
if __name__=='__main__':refine()
