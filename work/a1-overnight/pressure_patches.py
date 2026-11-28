"""Apply finite compliant contact patches to freely carried solids, then build the exact-solved-pose physics probes."""
from handle_ik import *
from carry_probe import build
from support_test import run_one
V='overnight_yielding_pads'
def solve(k):
    if plan[k]['freeze']:return
    p=plan[k];base='overnight_force_balance'
    if k=='stack_the_boxes_left_right':base='overnight_rollout_mpc_girdle'
    if not worker_path(k,base).is_file():base=p['variant']
    src=worker_path(k,base);z=dict(np.load(src));x=z['local'].copy();rows=[]
    for j,e in enumerate(specs[k]['windows']):
        if not e.get('object') or e.get('mode') in ('push','press'):continue
        if k.startswith('stack_the_boxes') and e.get('object')=='place_object':continue
        current=fk(x,prior['parents'],z['world_transform'])
        q=fit_grip(k,j,e,x,z,current,solid=True,transport=True,force_balance=True,pad_preload=True)
        rows.append(q)
    if not rows:return
    out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    (out/'config.json').write_text(json.dumps(dict(parent=base,source_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),material_solver_sha=sha(HERE/'handle_ik.py'),clavicle_solver_sha=sha(HERE/'girdle_reach.py'),normal_pad_target_mm=[-.47,-.26],peak_pad_compliance_mm=.75,events=rows)))
    evaluate(k,V);assess((V,k));audit_part((k,V));run_one((k,V));build(k,V);print(k,summarize(k,V)['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k in ['stack_the_boxes_left_right','single_pick_right_arm','sort_the_rubbish_2l2r','stack_the_boxes_right_left','collect_the_shoes','organize_the_glues_language','organize_the_teaboxes_language','organize_the_alarm_clocks','sort_the_rubbish_1l1r','single_pick_left_arm','pack_in_objects_part1','sort_the_rubbish_1l2r','sort_the_rubbish_2l1r','recovery_pick_objects_right_arm','recovery_pick_objects_left_arm','stack_a_beef_sandwich']:
        try:solve(k)
        except Exception:print(k,traceback.format_exc(),flush=True)
