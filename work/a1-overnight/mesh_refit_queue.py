"""Fit each remaining rigid grasp with real convex contact parts, support-table clearance and a gravity rollout."""
from rollout_seed_selection import *
from itertools import chain
import time
VERSION='overnight_collider_seating'
def keyframes(k,j):
    paths=sorted((HERE/'airborne').glob('*/'+k+'/'+str(j)+'/meta.json'))
    if not paths:return None
    p=paths[0];r=read(p);return dict(np.load(p.with_name('probe.npz'))),r
def solve_case(k):
    if plan[k]['freeze']:return
    vs=['overnight_gravity_selected','overnight_assumed_mass_search','overnight_yielding_pads',plan[k]['variant']]
    base=next(v for v in vs if worker_path(k,v).exists());src=worker_path(k,base);dest=folder/VERSION/k
    if (dest/'config.json').exists() and read(dest/'config.json').get('solver_sha')==sha(__file__) and (HERE/'scores'/VERSION/(k+'.json')).is_file():return
    z=dict(np.load(src));x=z['local'].copy();corn=tables[k].get('corners');assert corn;h=float(np.median(np.array(corn)[:,2]));events=[];start=time.time()
    for j,e in enumerate(specs[k]['windows']):
        obj=e.get('object',e.get('link'));pre=keyframes(k,j);g=fk(x,prior['parents'],z['world_transform'])
        if not obj or pre is None or (k.startswith('stack_the_boxes') and obj=='place_object'):continue
        model,q=pre;hulls=[model[key] for key in model if key.startswith('obj_')]
        # Hand-specific affordances are retained when fitting a handle, thin rod, tube or cup.
        fixture=k.startswith(('hang_the_cup','watering_plants','insert_the_','organize_the_colorful','store_the_tooth','organize_the_glues','arrange_the_tableware','organize_the_brushes'))
        try:
            prepared=setup(k,j,z,e);grade,history=prepared if prepared else (None,[])
            rec=fit_grip(k,j,e,x,z,g,solid=not fixture,transport=True,force_balance=True,pad_preload=True,contact_hulls=hulls,table_floor=h,candidate_grade=grade,housing=e.get('mode')=='food')
            events.append(dict(event=j,object=obj,hulls=len(hulls),selected=rec,screen=history))
        except Exception as exc:
            events.append(dict(event=j,object=obj,error=traceback.format_exc()));print(k,j,repr(exc),flush=True)
    if not any('selected' in e for e in events):return
    dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x));(dest/'config.json').write_text(json.dumps(dict(task=k,parent=base,source_sha=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha=sha(__file__),native_solver_sha=sha(HERE/'handle_ik.py'),episode=plan[k]['episode'],table_height=h,events=events)))
    evaluate(k,VERSION);assess((VERSION,k));audit_part((k,VERSION));run_one((k,VERSION));build(k,VERSION);q=summarize(k,VERSION);print('finished',k,round(time.time()-start,1),q['geometry_reasons'],flush=True)
if __name__=='__main__':
    keys=['single_pick_left_arm','recovery_pick_objects_right_arm','organize_the_alarm_clocks','sort_the_rubbish_2l2r','recovery_pick_objects_left_arm','single_pick_right_arm','stack_the_boxes_left_right','stack_the_boxes_right_left','sort_the_rubbish_1l1r','sort_the_rubbish_1l2r','sort_the_rubbish_2l1r','heat_the_food_in_the_microwave','collect_the_shoes','organize_the_brushes','organize_the_teaboxes_language','organize_the_glues_language','organize_the_colorful_cups','store_the_toothbrushes_part1','store_the_toothbrushes_part2','stack_a_beef_sandwich','pack_in_objects_part1']
    for k in keys:
        try:solve_case(k)
        except Exception:print('failed',k,traceback.format_exc(),flush=True)
