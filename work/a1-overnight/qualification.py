"""Compare like-for-like input and candidate receipts. Keep physical support and visibility as distinct evidence."""
import json
from pathlib import Path
from inspect_motion import *
from patchaudit import assess
from accept import check
from scipy import sparse
from load_policy import load_required,load_issue
def worker_path(k,v):
    if v=='registered_drawer':return run/'a1-drawer-register/worker.npz'
    return Path(specs[k]['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/k/'worker.npz'
def summarize(k,v):
    path=worker_path(k,v);digest=sha(path);out=HERE/'scores'/v/(k+'.json')
    if out.is_file() and read(out)['worker']==digest:
        saved=read(out)
        if not k.startswith('fold_') and '整张布面穿过手指' in saved['geometry_reasons']:
            saved['geometry_reasons'].remove('整张布面穿过手指');tmp=out.with_suffix('.correction');tmp.write_text(json.dumps(saved,ensure_ascii=False));tmp.replace(out)
        return saved
    old=evaluate(k,v);z=np.load(path);g=fk(z['local'],prior['parents'],z['world_transform'])
    reasons=[];nfail={}
    if v=='registered_drawer':
        cfg=read(run/'a1-drawer-register/config.json');test=cfg['geometry']
        if test['two_pads']!=test['contact_frames'] or test['cross']:reasons.append('校正抽屉接触')
    else:
        assess((v,k));reasons=check(k,v);audit=read(folder/v/(k+'.json'))
        for e in audit['events']:
            if 'geometry_error' in e:continue
            nfail[e['index']]=len(e['missing_patch' if e['action']=='push' else 'missing_opposition'])
    n=lambda spans:sum(b-a+1 for a,b in spans)
    rev=sum(n(e['order_reversed']) for e in old['events'])
    if rev:reasons.append('四指横向指序反转')
    # Use the calibrated jacket envelope on the actual native hand and forearm skin.
    bodyroot=run/'a1-body-contact';shape=np.load(bodyroot/'shape.npz');levels=shape['z'];support=shape['support']
    normal=np.stack([np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)],axis=1)
    body={};samp={};peak={}
    spine=names.index('Spine02')
    for s in 'LR':
        for part in ('hand','forearm'):
            mat=sparse.load_npz(bodyroot/(s+part+'.npz'));low=[]
            for f,M in enumerate(g):
                skin=mat@M[:,:3,:].transpose(0,2,1).reshape(-1,3)
                p=(skin-M[spine,:3,3])@M[spine,:3,:3]@shape['chest'].T
                zpos=np.clip((p[:,2]-levels[0])/(levels[1]-levels[0]),0,len(levels)-1.000001);j=zpos.astype(int);a=zpos-j
                bd=support[j]*(1-a[:,None])+support[j+1]*a[:,None]
                dist=np.maximum.reduce(((p[:,:2]@normal.T-bd).max(1),levels[0]-p[:,2],p[:,2]-levels[-1]))
                low.append(float(dist.min())*1000)
            body[s+part]=dict(severe=spans(np.array(low)<-22,2),min_mm=round(min(low),2))
        w=g[:,names.index(s+'_Hand')];acc=np.linalg.norm(np.diff(w[:,:3,3]*1000,n=2,axis=0),axis=1)
        samp[s]=round(float(np.percentile(acc,99)),2);peak[s]=round(float(acc.max()),2)
    if any(x['severe'] for x in body.values()):reasons.append('手或前臂进入躯干')
    if k.startswith('fold_') and v in ('overnight_hem','overnight_crease','overnight_cloth_follow','overnight_cloth_digits','overnight_cloth_swivel'):
        cfg=read(folder/v/k/'config.json');whole=cfg.get('whole_garment')
        if not whole or any(item['overlap_spans'] for item in whole):reasons.append('整张布面穿过手指')
    widthfail=[e['event'] for e in old['events'] if any(word in e['grip'] for word in ('方形','圆柱','握把','细杆')) and e['pad_count_median']<3]
    if widthfail:reasons.append('承力指腹数量不足')
    finger_check=[]
    if v in ('overnight_cups_handle_load_pinch3','overnight_cups_free_fingers','overnight_cups_spider_full','overnight_cups_supported_pair','overnight_cups_supported_elbow'):
        from finger_coordination import audit as check_fingers
        for event in specs[k]['windows']:
            finger_check.append(check_fingers(z['local'],prior['rest'],names,event['side'],event['begin'],event['end']))
        if any(entry['failed_frames'] for entry in finger_check):
            reasons.append('握持中四指弯曲失调或单指翘起')
    q=dict(key=k,variant=v,worker=digest,finger_coordination=finger_check,geometry_reasons=reasons,miss=sum(nfail.values()),order_frames=rev,body=body,world_accel_p99=samp,world_accel_peak=peak,events=old['events'],gate=old.get('gate'),shape_issues=widthfail)
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(q,ensure_ascii=False));tmp.replace(out);return q

def merit(q):
    return (max(q['world_accel_p99'].values()),sum(e['relative_accel_p99'] or 0 for e in q['events']),sum(e['pad_count_median'] for e in q['events']))

def choose(k):
    v=plan[k]['variant']
    if v in ('registered_drawer','outward_push'):
        f=HERE/'scores/overnight_registered'/(k+'.json')
        if f.is_file():
            q=read(f)
            if not q['geometry_reasons'] and max(q['world_accel_p99'].values())<=12 and max(e['relative_accel_p99'] for e in q['events'])<=8:return 'overnight_registered'
        return v
    base=summarize(k,v)
    from parts import audit_part
    def issues(q):
        v=q['variant'];audit_part((k,v));flags=list(q['geometry_reasons'])
        if any(e.get('peak_mm',0)>9 for e in (q.get('gate') or {}).get('events',[])):flags.append('瞬时深穿透需复核')
        wr=HERE/'wrench'/v/(k+'.json')
        if not flags and load_required(specs[k]['windows'],plan[k]['group']):
            from support_test import run_one
            run_one((k,v));msg=load_issue(read(wr) if wr.exists() else None,q['worker'])
            if msg:flags.append(msg)
        hold=HERE/'visual-holds.json'
        if hold.is_file():flags.extend(read(hold).get(k,{}).get(q['worker'],[]))
        phys=HERE/'failed-passive.json'
        if phys.is_file() and q['worker'] in read(phys).get(k,[]):flags.append('无驱动拿持失败')
        air=HERE/'failed-airborne.json'
        if air.is_file() and q['worker'] in read(air).get(k,[]):flags.append('离桌无驱动承重失败')
        record=HERE/'parts'/v/(k+'.json')
        if record.exists():
            for e in read(record)['events']:
                if 'error' in e or (e.get('witness_frames') is not None and e['witness_frames']!=e['frames']):
                    flags.append('抓持部位未核实')
        if k.startswith('hang_the_cup') and v=='overnight_exterior':
            audit=HERE/'scene'/v/(k+'.json')
            if not audit.is_file() or any(r['over4'] for r in read(audit)['parts']):flags.append('接近段穿透')
        if 'hearth' in k and plan[k]['variant']!='knob-brake-184--8.0':
            path=HERE/'knob_skin'/v/(k+'.json')
            ev=read(path) if path.exists() else {}
            roll=ev.get('trials',{}).get('1000-0.65-hand1')
            if not roll or ev.get('worker')!=q['worker'] or not roll['passed']:flags.append('旋钮无驱动角度待复验')
        if 'microwave' in k or v in ('overnight_front_face','overnight_drawer_press','overnight_door_escape'):
            from appliance import audit
            try:
                audit(k,v);cabinet=read(HERE/'appliance'/v/(k+'.json'))
                if any(x['hand_shell'] or x['forearm_shell'] or x.get('hand_peak_mm',0)>9 or x.get('forearm_inside_peak_mm',0)>14 for x in cabinet['sides'].values()):flags.append('固定炉壳穿透')
            except Exception:flags.append('未核实固定炉壳')
        if k.startswith('push_the_storagefurniture') and plan[k]['variant']!='registered_drawer':
            trials=[read(f) for f in (HERE/'drawer_free').glob('*/'+k+'.json')]
            matching=[t for t in trials if t['worker']==q['worker']]
            if not matching or not matching[0]['trials']['0.9-1']['passed']:flags.append('被动抽屉行程复验')
        a=max(q['world_accel_p99'].values())
        events=q['events'];cloth=HERE/'cloth_relative'/v/(k+'.json')
        if k.startswith('fold_') and cloth.is_file() and read(cloth)['worker']==q['worker']:events=read(cloth)['events']
        if a>12 or max((e['relative_accel_p99'] or 0 for e in events),default=0)>8:flags.append('平滑度')
        return flags
    initial=issues(base);alternatives=[]
    for dv in ('overnight_surface','overnight_material','overnight_polish','overnight_contact','overnight_affordance','overnight_patch','overnight_tail','overnight_free_reach','overnight_handle_reach','overnight_handle_polish','overnight_exterior','overnight_arm_branch','overnight_pronation','overnight_trim','overnight_solid','overnight_balance','overnight_finger_track','overnight_joint','overnight_hem','overnight_bounded_body','overnight_cavity','overnight_load','overnight_crease','overnight_supported','overnight_front_face','overnight_transport','overnight_knob_fit','overnight_knob_approach','overnight_knob_balanced','overnight_drawer_press','overnight_finger_space','overnight_native_bounds','overnight_door_escape','overnight_cloth_follow','overnight_compliant_carry','overnight_hook','overnight_rollout','overnight_rollout_fine','overnight_shell_route','overnight_force_balance','overnight_cloth_digits','overnight_stance_reach','overnight_rollout_contact','overnight_knob_wrench','overnight_drawer_impedance','overnight_cloth_swivel','overnight_food_access'):
        if not (HERE/'checks'/dv/(k+'.json')).exists():continue
        candidate=summarize(k,dv)
        if issues(candidate):continue
        a,b,c=merit(base);x,y,z=merit(candidate)
        if x>max(12.,a*1.12,a+1.8) or y>max(5.,b*1.15+2):continue
        if initial or x<a*.84 or y<b*.75-.5 or z>c+.8:
            cost=x+.45*y-.3*z-(2 if dv=='overnight_exterior' else 0)
            if 'hearth' in k:
                model=read(HERE/'knob_skin'/dv/(k+'.json'))
                nominal=model['trials']['1000-0.65-hand1'];low=model['trials'].get('1000-0.45-hand1',{})
                cost+=3*nominal['rmse_deg']+abs(nominal['final_deg']-model['reference_deg'])+(0 if low.get('passed') else 12)
            alternatives.append((cost,dv))
    return min(alternatives)[1] if alternatives else v

def safe(k):
    try:summarize(k,plan[k]['variant'])
    except Exception:(HERE/(k+'.score-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(7) as pool:list(pool.map(safe,[k for k,v in plan.items() if not v['freeze']]))
