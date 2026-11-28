"""Geometry-relative candidates for the audited precision-pinch events.

This does not modify published workers or certify a task. Each event and seed
keeps its own evidence, including rejected fits. No trajectory is resampled.
"""
import concurrent.futures
import json
import os
from pathlib import Path


def fit_event(item):
    from precision_contact import Precision, dest, np
    key,event=item['task'],item['event']
    path=dest/'affordance-review'/key
    path.mkdir(exist_ok=True)
    label='opposed-selfclear' if os.getenv('A1_NATIVE_PALM_CLEARANCE')=='1' else 'opposed-contact'
    if os.getenv('A1_GRASP_PRIOR'):label+='-prior'
    if os.getenv('A1_NATIVE_THUMB_HINGES')=='1':label+='-hinge'
    receipt=path/f'event-{event}-{label}-batch.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    result=dict(task=key,event=event,source_worker_sha256=item['source_worker_sha256'],
                status='candidates_only_not_accepted',candidates=[])
    try:
        import hashlib
        assert hashlib.sha256((dest/key/'worker.npz').read_bytes()).hexdigest()==item['source_worker_sha256']
        context=Precision(key,event)
        for i,grip in enumerate(context.solve()):
            name=f'event-{event}-pinch-{label}-batch{i}.npz'
            np.savez_compressed(path/name,**grip)
            result['candidates'].append(dict(file=name,depth_mm=float(grip['depth']),
                cross=int(grip['cross']),normal_dot=float(grip['measured_normal_dot']),
                palm_cross=int(grip['palm_cross']),
                target_error_mm=grip['measured_target_error_mm'].tolist()))
    except Exception as exc:
        result['error']=str(exc)
    receipt.write_text(json.dumps(result,indent=2))
    return result


def main():
    from precision_contact import dest
    root=dest/'affordance-review'
    approved=json.loads((root/'human-approval.json').read_text())
    # The audited rows explicitly exclude the protected first eleven tasks.
    audit=json.loads((root/'audit.json').read_text())
    protected={row['task'] for row in audit if row['human_approved']}
    assert len(protected)==11
    items=json.loads((root/'opposed-contact-audit.json').read_text())['reports']
    items=[x for x in items if x['state']=='rejected_contact_normal_screen'
           and x['task']!='insert_the_markpen_in_penholder_right_arm']
    assert all(x['task'] not in protected for x in items)
    os.environ.update(PRECISION_CAMERA_BODY='1',PRECISION_STABLE_SECTION='1',
                      PRECISION_CONTACT_RISE='0',PRECISION_CONTACT_WEIGHT='8')
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(fit_event,items):
            print(json.dumps(result),flush=True)


if __name__=='__main__':main()
