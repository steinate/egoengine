"""Freeze the exact seed and executable used by the final refinement, per task."""
from select_release import root,read
import sys,shutil,json,hashlib
def save(k):
    d=root/'production/final'/k;c=read(d/'pinch.json');r=read(d/'recipe.json')
    if c.get('post_solver')=='free_roll.py':tool='free_roll.py';seed=c['free_roll_seed']
    elif c.get('contact_ik'):tool='contact_ik.py';seed=c['contact_ik']['seed']
    else:raise ValueError(f'Unexpected final solver {k}')
    p=root/seed/'final'/k;dr=d/'solver-input';dr.mkdir(exist_ok=True)
    for f in ('worker.npz','pinch.json'):shutil.copy2(p/f,dr/f)
    r.update(steps=['rerun_solver.py '+k+' --run <run> --out <new-worker.npz>'],final_solver=tool,initial_stage=seed,initial_files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in dr.iterdir()},published_motion_sha256=c['output_sha256'])
    (d/'recipe.json').write_text(json.dumps(r,ensure_ascii=False,indent=1))
if __name__=='__main__':save(sys.argv[1])
