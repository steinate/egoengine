from handle_ik import *
import os
V=os.environ.get('A1_SOLID_VARIANT','overnight_solid')
def solid(k):
    row=specs[k];p=plan[k]
    if p['freeze'] or not any(e.get('object') for e in row['windows']):return
    if p['group']=='关节机构操作' or k.startswith(('watering','hang_the_cup','organize_the_colorful','insert_the_')):return
    versions=[v for v in ['overnight_free_reach','overnight_contact','overnight_material',p['variant']] if worker_path(k,v).is_file() and (HERE/'checks'/v/(k+'.json')).is_file()]
    def loss(v):
        q=summarize(k,v);return len(q['geometry_reasons'])*20+q['miss']*.05+max(q['world_accel_p99'].values())*.3
    base=min(versions,key=loss);z=dict(np.load(worker_path(k,base)));x=z['local'].copy();events=[]
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True)
    if (d/'config.json').exists():return
    for j,e in enumerate(row['windows']):
        if not e.get('object') or e.get('mode') in ('push','press'):continue
        if any(e['side']==p0['side'] and e['object']==p0.get('object') and e.get('start',e.get('begin'))>=p0.get('start',p0.get('begin')) and e.get('end_exclusive',e.get('end'))<=p0.get('end_exclusive',p0.get('end')) for p0 in row['windows'][:j]):continue
        try:
            answer=fit_grip(k,j,e,x,z,fk(x,prior['parents'],z['world_transform']),solid=True,transport=V in ('overnight_transport','overnight_force_balance'),force_balance=V=='overnight_force_balance');events.append(answer)
        except Exception as ex:events.append(dict(event=j,error=repr(ex)))
    if not any('seed' in rr for rr in events):raise ValueError(events)
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(key=k,parent=base,parent_sha256=sha(worker_path(k,base)),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),pose_solver_sha256=sha(HERE/'handle_ik.py'),patch_selector_sha256=sha(HERE/'solid_parts.py'),events=events),ensure_ascii=False))
    evaluate(k,V);assess((V,k));print(k,summarize(k,V)['geometry_reasons'],flush=True)
    if V in ('overnight_transport','overnight_force_balance'):
        from support_test import run_one
        run_one((k,V))
if __name__=='__main__':
    keys=[k for k,r in plan.items() if not r['freeze']]
    priority=['stack_the_boxes_right_left','stack_the_boxes_left_right','sort_the_rubbish_2l2r','stack_a_beef_sandwich','organize_the_alarm_clocks','sort_the_table_waste','arrange_the_tableware','sort_the_rubbish_1l1r','pack_in_objects_part1','collect_the_shoes']
    if V=='overnight_force_balance':
        pending=read(HERE/'force-task-keys.json');priority=[k for k in priority if k in pending];keys=list(pending)
    for k in dict.fromkeys(priority+keys):
        try:solid(k)
        except Exception:(HERE/(k+'.solid-error')).write_text(traceback.format_exc())
