"""Inventory each published action against affordance, native joints, contact timing and camera provenance."""
from refine import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
ROOT=dest/'affordance-review'
def intent(key,event):
    obj=str(event.get('object',''))
    if key.startswith('fold_'):return 'cloth_edge_pinch'
    if 'toothbrush' in key:
        return 'slender_precision_pinch' if obj=='tooth_brush' else 'cylindrical_wrap' if obj=='tooth_paste' else 'geometry_and_intent_required'
    if 'flower' in key or 'markpen' in key or obj in ('brush_pen','knife','fork'):return 'slender_precision_pinch'
    if key.startswith('pull_the_storage'):return 'four_finger_hook_pull'
    if key.startswith('push_the_storage'):return 'palm_push'
    if 'sandwich' in key:return 'opposed_flat_pads'
    if 'stack_the_boxes' in key:return 'bilateral_rim' if obj=='place_object' else 'palmar_cuboid'
    if key.startswith('hang_the_cup'):return 'body_wrap_keep_handle_free'
    if obj=='plate':return 'opposed_flat_pads'
    if key.startswith('organize_the_glues'):return 'cylindrical_wrap'
    if key.startswith('organize_the_teaboxes'):return 'palmar_cuboid'
    if 'cup' in key or key.startswith(('pour_water','watering_')):return 'handle_wrap'
    if key.startswith(('pour_Baijiu','pour_redwine')):return 'cylindrical_wrap'
    if 'rotate_' in key:return 'opposed_rotational_contact'
    if key.startswith(('open_','close_','heat_')):return 'mechanism_contact_requires_part_geometry'
    return 'geometry_and_intent_required'
def one(row):
    k=row['key'];p=dest/k;z=dict(np.load(p/'worker.npz'));x=z['local'];G=fk(x,parents,z['world_transform']);fs=sources(row);oldz=np.load(p/'source.npz');g0=fk(oldz['local'],parents,oldz['world_transform'])
    record=dict(task=k,episode=row['episode'],worker_sha256=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest(),human_approved=k in approved,cameras={},events=[],hands={},status='pending_visual_and_transfer_validation')
    for cam in (row['recorded_view'],'front'):
        rec=read(dest/'review'/k/cam/'render.json');h=hashlib.sha256((p/cam/'extrinsics.npz').read_bytes()).hexdigest();record['cameras'][cam]=dict(source_matches=h==row['inputs'][cam][1],render_matches=h==rec['inputs'][1],worker_matches=record['worker_sha256']==rec['inputs'][0])
    baseline=contacts(row,G,g0,fs)
    for s in 'LR':
        a=angles(x,rest,names,s);q,bad=limits(x,G,s);cross=hits_all(G,skins[s]);spread=np.ptp(a,axis=1);record['hands'][s]=dict(violations=int(bad.sum()),cross_frames=np.flatnonzero(cross).tolist(),elbow=q['肘横移'],four_finger_flexion_spread_deg=np.percentile(spread,95,axis=0).tolist())
    for j,ev in enumerate(row['events']):
        s=ev['side'][0].upper();a,b=ev['start'],ev['end_exclusive'];ii=np.arange(a,b);sk=skins[s];F=fs[j];measure=next(v for v in baseline if v['event']==j);kind=intent(k,ev)
        result=dict(event=j,side=s,object=ev.get('object') or ev.get('link'),intent=kind,start=a,end=b,measured=measure,needs_part_geometry=(kind.endswith('required') or kind=='mechanism_contact_requires_part_geometry'))
        if isinstance(F,Field):
            chunks=[];drifts=[];near=[];first_contact=None
            for f in np.array_split(ii,max(1,len(ii)//24)):
                v=whole_skin(G[f],sk);d=F.query(v,f)*1000
                pd=np.stack([abs(d[:,ix]).min(1) for ix in sk.tip],1);near.extend(pd.tolist())
            near=np.array(near);pinch=(near[:,0]<3)&(near[:,1]<3);wrap=(near[:,0]<3)&((near[:,1:]<3).sum(1)>=2)
            required=pinch if kind in ['slender_precision_pinch','cloth_edge_pinch'] else wrap
            if kind in ['palm_push','mechanism_contact_requires_part_geometry','geometry_and_intent_required']:
                result['contact_rule_provisional']=True
                required=near.min(1)<3
            result['required_contact_fraction']=float(required.mean());result['contact_missing_frames']=ii[~required].tolist()
            T=F.T;H=G[:,jids(s)[2]];rel=np.einsum('nij,njk->nik',np.linalg.inv(T),H);dp=np.linalg.norm(np.diff(rel[ii,:3,3],axis=0),axis=1)*1000
            result['relative_wrist_speed_p95_mm_frame']=float(np.percentile(dp,95)) if len(dp) else 0
            moved=np.r_[False,np.linalg.norm(np.diff(T[ii,:3,3],axis=0),axis=1)>.00025]
            rotated=np.r_[False,np.linalg.norm(matrot(tr(T[ii[:-1],:3,:3])@T[ii[1:],:3,:3]),axis=1)>.003]
            result['object_moving_without_required_contact_frames']=ii[(moved|rotated)&~required].tolist()
        result['reasons']=[]
        if measure.get('hand_depth_max_mm',0)>4:result['reasons'].append('skin_penetration')
        if result.get('required_contact_fraction',1)<.95:result['reasons'].append('missing_required_contact')
        if result.get('object_moving_without_required_contact_frames'):result['reasons'].append('motion_before_or_without_contact')
        if result['needs_part_geometry']:result['reasons'].append('affordance_not_verified')
        record['events'].append(result)
    record['reasons']=sorted({v for e in record['events'] for v in e['reasons']}|{r for h in record['hands'].values() for r,flag in [('joint_limit',h['violations']),('finger_cross',len(h['cross_frames'])),('elbow_jitter',h['elbow']['frames'])] if flag})
    (ROOT/'tasks'/f'{k}.json').write_text(json.dumps(record,ensure_ascii=False));print(k,','.join(record['reasons']) or 'geometry-screen-clear',flush=True);return record
approved=set()
def main():
    global approved
    ROOT.mkdir(exist_ok=True);(ROOT/'tasks').mkdir(exist_ok=True);index=read(dest/'index.json');base=[r for r in index if r['cat']=='基础操作'];approved={r['key'] for r in base[:11]}
    receipts={k:dict(worker_sha256=hashlib.sha256((dest/k/'worker.npz').read_bytes()).hexdigest(),source='用户明确确认基础操作前11项人工通过') for k in approved}
    approval_path=ROOT/'human-approval.json'
    if approval_path.exists():
        saved=read(approval_path)
        assert set(saved)==set(receipts), 'Approval task list changed; do not infer new approvals'
        assert all(saved[k]['worker_sha256']==receipts[k]['worker_sha256'] for k in saved), 'A human-approved motion changed; preserve the approved version'
    else:approval_path.write_text(json.dumps(receipts,ensure_ascii=False,indent=2))
    # Fork only after cached rig input has been materialized.
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:rows=list(pool.map(one,index))
    (ROOT/'audit.json').write_text(json.dumps(rows,ensure_ascii=False))
    summary=dict(total=len(rows),human_approved=len(approved),pending=[r['task'] for r in rows if not r['human_approved']],reason_counts={tag:sum(tag in r['reasons'] and not r['human_approved'] for r in rows) for tag in sorted({t for r in rows for t in r['reasons']})})
    (ROOT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
