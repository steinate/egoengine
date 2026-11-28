"""Enumerate semantic pinch orientations before full-body trajectory solving.

No recorded camera, object, time, or approved output is modified. Mirrored pad
assignments and approach rolls are hypotheses, never a task-specific override.
All candidate sources and rejection measurements are retained.
"""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys


def variant(args):
    key,event,aligned,swap,roll,out=args
    os.environ.update(A1_NATIVE_THUMB_HINGES='1',A1_NATIVE_PALM_CLEARANCE='1',
        A1_GRASP_PRIOR='native_pinch',PRECISION_CAMERA_BODY='1',
        PRECISION_STABLE_SECTION='1',PRECISION_CONTACT_RISE='0',
        PRECISION_CONTACT_WEIGHT='8',A1_GRASP_INITIAL_REACH_ONLY='1',
        A1_CANDIDATE_FOREARM_DEG='70',A1_CANDIDATE_WRIST_FLEX_DEG='45',
        A1_CANDIDATE_WRIST_DEV_DEG='18',A1_REACH_ALIGNED_GRASP=str(aligned),
        A1_OPPOSED_PAD_SWAP=str(swap),PRECISION_PALM_ROLL_DEG=str(roll))
    from precision_contact import Precision,np
    c=Precision(key,event);report=[]
    for seed,grip in enumerate(c.solve()):
        name=f'aligned{aligned}-swap{swap}-roll{roll}-seed{seed}.npz'
        path=Path(out)/name;np.savez_compressed(path,**grip)
        q=dict(file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            depth_mm=float(grip['depth']),digit_cross=int(grip['cross']),
            palm_cross=int(grip['palm_cross']),normal_dot=float(grip['measured_normal_dot']),
            target_error_mm=grip['measured_target_error_mm'].tolist())
        q['static_geometry_pass']=not(q['digit_cross'] or q['palm_cross']) and q['depth_mm']<=3 and q['normal_dot']<-.6 and max(q['target_error_mm'])<=3
        q['task_accepted']=False
        report.append(q)
    return report


def main(key,event='0'):
    event=int(event)
    from precision_contact import dest,read
    root=dest/'affordance-review'
    assert key not in read(root/'human-approval.json')
    assert key in {r['task'] for r in read(root/'audit.json')}
    source_hash=hashlib.sha256(Path(__file__).with_name('precision_contact.py').read_bytes()).hexdigest()[:12]
    label='event-'+str(event)+'-pinch-multistart-'+source_hash
    if os.getenv('PRECISION_ASSISTED_PINCH')=='1':label+='-tripod'
    out=root/key/label;out.mkdir(exist_ok=True)
    rolls=[int(x) for x in os.getenv('A1_MULTISTART_ROLLS','-90,0,90').split(',')]
    items=[(key,event,a,s,r,str(out)) for a in [0,1] for s in [0,1] for r in rolls]
    result=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for rows in pool.map(variant,items):
            result.extend(rows)
            (out/'candidates.json').write_text(json.dumps(result,indent=2))
            print(json.dumps(rows),flush=True)
    print('FINISHED',len(result),'static passes',sum(r['static_geometry_pass'] for r in result),out,flush=True)


if __name__=='__main__':main(*sys.argv[1:])
