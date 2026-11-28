"""Write an evidence-bound task list with the exact displayed motion, test scope and repair state."""
import html,json,time,tempfile,os
from collections import Counter
from pathlib import Path
from notes import note
from load_policy import load_required,load_issue
D=Path.home()/'Downloads';A=Path.home()/'Documents/Codex/artifacts';B=A/'a1-overnight'
load=lambda p:json.loads(p.read_text())
plan=load(B/'manifest.json')
ledger=load(A/'a1-all-grasps/ledger.json')
def details(k,v):
    p=B/'scores'/v/(k+'.json')
    return load(p) if p.is_file() else None
def matched_stop(k,motion):
    for path in (B/'drawer_stop').glob('*/'+k+'.json'):
        t=load(path)
        if t['worker']==motion:return t

def physical(k,motion):
    stop=matched_stop(k,motion)
    if stop:
        t=stop['tests'][0];ctl=stop['tests'][-1];strong=all(a['passed'] for a in stop['tests'][:3]);label='通过' if strong and abs(ctl['final_mm'])<.1 else '未通过'
        return f"带原资产闭合端限位的自由滑轨移动 {t['final_mm']} 毫米，记录 {t['reference_mm']} 毫米，行程 RMSE {t['rmse_mm']} 毫米，三档端止刚度复测{label}"
    for path in (B/'lid_gravity').glob('*/'+k+'.json'):
        test=load(path)
        if test.get('worker')!=motion:continue
        trial=test['tests'][0];control=test['tests'][-1];auth='资产标注' if test['measured_mass'] else '假设'
        ok=trial['passed'] and not control['with_hand'] and abs(control['final_deg'])<1
        return f"带重力的自由桶盖（{auth}{1000*trial['mass_kg']:.0f} 克）打开 {trial['final_deg']}°，记录 {trial['reference_deg']}°，移开手为 {control['final_deg']}°，"+('通过' if ok else '未通过')
    for f in (B/'passive').glob('*/'+k+'/result.json'):
        trial=load(f)
        if trial.get('worker_sha256')==motion:
            return '本版无驱动试验'+('通过' if trial['result']['passed'] else '未通过')
    p=ledger[k].get('passive')
    if p and p.get('worker_sha256')==motion:return '原姿态无驱动试验'+('通过' if p['result']['passed'] else '未通过')
    for path in (B/'mechanics').glob('*/'+k+'.json'):
        trial=load(path)
        if trial.get('worker_sha256')==motion:
            hinge=trial['passive_hinge'].get('0.35kg-hand1',{})
            if 'final_delta_deg' in hinge:return '无驱动铰链转动 '+str(hinge['final_delta_deg'])+'°，记录轨迹 '+str(trial['reference_delta_deg'])+'°'
    for path in (B/'knob_skin').glob('*/'+k+'.json'):
        trial=load(path)
        if trial.get('worker')!=motion:continue
        sample=trial['trials'].get('1000-0.65-hand1')
        if not sample:continue
        outcome='通过' if sample['passed'] else '未通过'
        return f"全指垫被动旋钮模型（55 克，摩擦系数 0.65）转过 {sample['final_deg']}°，重建参照 {trial['reference_deg']}°，角度 RMSE {sample['rmse_deg']}°，{outcome}"
    for path in (B/'drawer_free').glob('*/'+k+'.json'):
        trial=load(path)
        if trial['worker']==motion:
            t=trial['trials']['0.9-1'];label='通过' if t['passed'] else '未通过'
            return f"无驱动滑轨模型中抽屉移动 {t['final_mm']} 毫米，重建参照 {t['reference_mm']} 毫米，起动前偏移 {t['precontact_excursion_mm']} 毫米，{label}"
    for path in (B/'door_pressure').glob('*/'+k+'.json'):
        trial=load(path)
        if trial['worker']==motion:
            t=trial['trials']['0.35-1'];label='通过' if t['passed'] else '未通过'
            return f"无驱动铰链模型中门转动 {t['final_deg']}°，重建参照 {t['signal_deg']}°，开始交互前偏移 {t['precontact_peak_deg']}°，{label}"
    return '未验证整段无驱动操作'
def support_note(k,v,motion):
    trial=B/'wrench'/v/(k+'.json')
    if not trial.is_file():return ''
    rec=load(trial)
    if rec.get('worker')!=motion or rec.get('schema')!=2:return ''
    rows=[]
    for e in rec['events']:
        if 'error' in e:continue
        rows.append(str(e['stable'][0])+'/'+str(e['tested']))
    return ('；离桌时重力支撑抽样 '+ '、'.join(rows)+' 帧') if rows else ''

def matching_airborne(k,motion):
    matches={}
    for p in (B/'airborne').glob('*/'+k+'/*/result.json'):
        t=load(p)
        if t['worker']==motion:matches[t['event']]=p
    return list(matches.values())
def reasons(k,s):
    bad=list(s['geometry_reasons'])
    if any(e.get('peak_mm',0)>9 for e in (s.get('gate') or {}).get('events',[])):bad.append('目标网格有超过 9 毫米的瞬时穿透读数，需复核')
    verdict=physical(k,s['worker'])
    if 'hearth' in k and plan[k]['variant']!='knob-brake-184--8.0' and s['variant'].startswith('overnight') and verdict=='未验证整段无驱动操作':bad.append('待核实整段被动旋钮转动')
    if verdict.endswith('未通过'):
        bad.append('旋钮被动转动未通过' if 'hearth' in k else '无驱动抽屉行程未通过' if k.startswith('push_the_storagefurniture') else '无驱动关门未通过' if k.startswith('close_the_microwave') else '物体自由承重或随手运动未通过')
    if s['variant'].startswith('overnight') and k.startswith(('hang_the_cup_on_rack','insert_the_flower_in_vase','insert_the_markpen_in_penholder')) and verdict=='未验证整段无驱动操作':
        bad.append('本版尚待整段无驱动拿持回放')
    for f in (B/'native_fixture_trials').glob('*/'+k+'.json'):
        test=load(f)
        if test['inputs']['worker']!=s['worker']:continue
        t=test['trials']
        if not all(t[mode+'-0.65']['passed'] and not t[mode+'-no-hand']['passed'] for mode in ('full','hold')):
            bad.append('原生碰撞体按原质量复测，完整拾取或离桌持握未通过')
        break
    support=B/'wrench'/s['variant']/(k+'.json')
    if load_required([e['window'] for e in plan[k]['events']],plan[k]['group']):
        msg=load_issue(load(support) if support.is_file() else None,s['worker'])
        if msg:bad.append(msg)
    for air in matching_airborne(k,s['worker']):
        test=load(air)
        if test['worker']==s['worker'] and not test['trials']['0.05-0.65']['passed']:
            bad.append('本版离桌阶段的无驱动承重未通过')
            break
    for receipt in (B/'airborne').glob('*/'+k+'/*/authored_mass.json'):
        record=load(receipt)
        if record['worker']!=s['worker']:continue
        trial=record['trials'].get('0.65',{})
        if not trial.get('passed'):
            bad.append('按原资产质量复验离桌保持未通过')
            break
        if record.get('no_hand',{}).get('passed'):
            bad.append('撤掉手后负对照仍可跟随，无法归因于手部接触')
            break
        if trial.get('peak_normal_per_contact_N',0)>80:
            bad.append('载荷回放出现超过 80 N 的单接触冲击，须复核初始重叠和碰撞代理')
            break
    if k.startswith('stack_the_boxes'):
        for f in (B/'airborne').glob('*/'+k+'/*/loaded-trial.json'):
            receipt=load(f)
            if receipt['worker']==s['worker'] and not receipt['trials']['nominal']['passed']:
                bad.append('托盘与两块方块同时解除驱动的承载试验未通过')
                break
    if not bad and s['variant'].startswith('overnight'):
        if k.startswith('push_the_storagefurniture') and plan[k]['variant']!='registered_drawer' and not matched_stop(k,s['worker']) and not any(load(f)['worker']==s['worker'] for f in (B/'drawer_free').glob('*/'+k+'.json')):
            bad.append('本版尚待无驱动推抽屉试验')
        if k.startswith(('sort_the_rubbish','recovery_pick_objects','stack_the_boxes','collect_the_shoes','organize_the_brushes','heat_the_food','organize_the_alarm_clocks','single_pick','pack_in_objects')):
            required={int(f.parent.name) for f in (B/'airborne').glob('*/'+k+'/*/meta.json')}
            tested={load(p)['event'] for p in matching_airborne(k,s['worker'])}
            if required-tested:bad.append('本版尚待复验全部离桌拿持段')
    audit=B/'visual-holds.json'
    if audit.is_file():
        bad.extend(load(audit).get(k,{}).get(s['worker'],[]))
    if max(s['world_accel_p99'].values())>12:bad.append('腕部加速度偏高')
    measured=s['events'];cloth=B/'cloth_relative'/s['variant']/(k+'.json')
    if k.startswith('fold_') and cloth.is_file() and load(cloth)['worker']==s['worker']:measured=load(cloth)['events']
    if max((e['relative_accel_p99'] or 0 for e in measured),default=0)>8:bad.append('手腕相对物体不稳')
    part=B/'parts'/s['variant']/(k+'.json')
    target_expected=k.startswith(('hang_the_cup_on_rack','watering_plants','insert_the_markpen','insert_the_flower','organize_the_glues','store_the_toothbrushes')) or k in ('organize_the_colorful_cups','arrange_the_tableware','organize_the_brushes')
    if target_expected and (not part.is_file() or load(part).get('worker')!=s['worker']):
        bad.append('待逐帧核实实际抓持部位')
    if part.is_file():
        evidence=load(part)
        if evidence['worker']==s['worker']:
            for e in evidence['events']:
                if 'error' in e:
                    bad.append('目标部位尚待网格定位');break
                if e.get('witness_frames') is not None and e['witness_frames']<e['frames']:
                    bad.append('指腹未全程落在目标部位');break
    if k.startswith('hang_the_cup_on_rack') and s['variant'].startswith('overnight'):
        scene=B/'scene'/s['variant']/(k+'.json')
        if not scene.is_file() or load(scene)['worker']!=s['worker']:bad.append('待复核接近、释放和杯架间隙')
        elif any(v['sustained'] for v in load(scene)['parts']):bad.append('接近、释放或杯架处持续穿透')
    cabinet=B/'appliance'/s['variant']/(k+'.json')
    if ('microwave' in k or k.startswith('push_the_storagefurniture') or s['variant'] in ('overnight_front_face','overnight_drawer_press','overnight_door_escape')) and cabinet.exists():
        measure=load(cabinet)
        if measure['worker']==s['worker'] and any(x['hand_shell'] or x['forearm_shell'] for x in measure['sides'].values()):bad.append('手或前臂穿过固定炉壳' if 'microwave' in k else '手或前臂穿过固定柜体')
        if measure['worker']==s['worker'] and any(x.get('hand_peak_mm',0)>9 or x.get('forearm_inside_peak_mm',0)>14 for x in measure['sides'].values()):
            bad.append('固定外壳出现深穿透读数，需复核发生帧')
    if 'microwave' in k:
        for path in (B/'appliance_witness').glob('*/'+k+'.json'):
            test=load(path)
            if test['worker']!=s['worker']:continue
            for side,frames in test['intersections'].items():
                if side=='food':continue
                identified=[f['frame'] for f in frames if f['peak_local_edge_mm']>1.5 and sum(f['crossings'].values())>=3]
                if any(t+1 in identified for t in identified):
                    bad.append(('左' if side=='L' else '右')+'手网格与固定炉壳相交，共 '+str(len(identified))+' 帧')
            break
    if s['variant'].startswith(('overnight_matched','overnight_drawer_stance_','overnight_slider_seating','overnight_surface_servo','overnight_slider_pad_sharing','overnight_beam_push')) and k.startswith('push_the_storagefurniture'):
        path=B/'drawer_free'/s['variant']/(k+'.json')
        if path.is_file():
            t=load(path)['trials']['0.9-1']
            if t['frames_two_front_pads']<.85*t['window_frames']:bad.append('正面板上的多指垫接触不足')
    cloth=B/'cloth_witness'/s['variant']/(k+'.json')
    if k.startswith('fold_') and cloth.exists():
        witness=load(cloth)
        if witness['worker']==s['worker']:
            for j,rows in enumerate(witness['events']):
                frames={f['frame'] for f in rows if f['edges']>=3 and f['max_interior_edge_mm']>1.5}
                if any(t+1 in frames for t in frames):bad.append(f'第 {j+1} 段全布面与手网格相交，共 {len(frames)} 帧')
    return bad
def frustum(k):
    f=B/'camera_target'/(k+'.json')
    if not f.exists():return []
    return [e for e in load(f)['events'] if e.get('certified_outside',0)]
def scene_issue(k,v,stage=None):
    path=B/'scene-pairing.json'
    entry=load(path).get(k,{}) if path.exists() else {}
    if not entry:return ''
    if stage is None:
        receipt=B/'media'/v/k/'front/render.json'
        stage=load(receipt)['inputs'][2] if receipt.is_file() else entry['stage']
    known=entry.get('by_stage',{})
    if stage in known:return known[stage]
    if stage==entry['stage']:return entry['reason']
    from registered_integrity import check_receipt
    import hashlib
    folder=B/'registered_scene'/k
    if (folder/'scene-check.json').exists() and (folder/'replay.usda').exists():
        receipt=load(folder/'scene-check.json')
        if check_receipt(receipt) and hashlib.sha256((folder/'replay.usda').read_bytes()).hexdigest()==stage:
            return ''
    return '当前成片的场景文件尚未和来源资产完成配对。'
from candidate_evidence import evidence as candidate_evidence
def log_status():
    published=load(B/'published.json') if (B/'published.json').exists() else {}
    pressure=load(B/'pressure_results.json') if (B/'pressure_results.json').exists() else {}
    origins=load(B/'status/source-origin.json') if (B/'status/source-origin.json').is_file() else {}
    result=[]
    for k,row in plan.items():
        source=row['variant'];v=published.get(k,{}).get('variant',source);q=details(k,v)
        tested=[x.parent.name for x in (B/'checks').glob('overnight*/'+k+'.json')]
        repaired=k in published and v!=source
        if row['freeze']:status=row['freeze']+'，已锁定';reason=[];text='';physics='见原任务记录'
        elif q:
            reason=reasons(k,q);text=note(k);physics=physical(k,q['worker'])
            if repaired and (B/'seen-new.json').exists():text=load(B/'seen-new.json').get(k,{}).get('note',text)
            status=('新版双视角已更新' if repaired else ('已有复验版已同步到原网页' if k in published else '当前版几何与平滑度复验通过')) if not reason else '待修'
            if physics.endswith('未通过') or any('无驱动承重未通过' in issue for issue in reason):status='无驱动物理待修'
        else:status='正在复验';reason=[];text=note(k);physics='待检查'
        pairing=scene_issue(k,v)
        if pairing and not row['freeze']:
            text+=' '+pairing
            if not reason and repaired:status='动作已修，场景配对待核'
        if not row['freeze']:
            for e in frustum(k):
                text+=f" 官方机位第 {e['event']+1} 段交互中，整个目标网格至少 {e['certified_outside']}/{e['frames']} 帧在画面外。"
                if 2*e['certified_outside']>=e['frames'] and not reason:
                    status='官方画面不足以验收'
        if q and not row['freeze']:physics+=support_note(k,v,q['worker'])
        exact_air=matching_airborne(k,q['worker']) if q else []
        for air in exact_air:
            test=load(air)
            if not q or test['worker']!=q['worker']:continue
            trial=test['trials']['0.05-0.65'];passed='通过' if trial['passed'] else '未通过'
            physics+=f"。物体 {test['object']} 在第 {test['frames'][0]}–{test['frames'][1]-1} 帧的离桌无驱动试验{passed}（假定 50 克、摩擦系数 0.65，最大偏移 {trial['max_carry_error_mm']} 毫米、转角偏差 {trial['max_carry_rotation_deg']}°）"
        for air in exact_air:
            proof=air.with_name('authored_mass.json')
            if proof.is_file():
                data=load(proof)
                if data['worker']==q['worker']:
                    t=data['trials']['0.65']
                    physics+=f"。按资产署名质量 {data['mass_kg']*1000:.0f} 克并赋予原始起始速度复验 {data['object']}，偏移 {t['max_carry_error_mm']} 毫米，角差 {t['max_carry_rotation_deg']}°，{'通过' if t['passed'] else '未通过'}"
        checked=B/'rgb_refit'/k/'observed.json'
        if checked.is_file():
            observations=load(checked)
            for test in observations['tests']:
                if test['independently_confirmed']:
                    lo,hi=test['bounds']
                    text+=f" 第 {lo}–{hi} 帧的关节重建存在源画面可证的偏差。用头部 RGB 重估局部角度后，独立腕部画面的平均位移残差从 {test['wrist_old_px'][0]:.1f} 降至 {test['wrist_new_px'][0]:.1f} 像素。此值来自独立试算，网页视频沿用原轨迹。"
        flow=B/'rgb_motion'/(k+'.json')
        if flow.is_file():
            diag=load(flow);views=diag['observations'];head={f['f']:f for f in views.get('head',[])};other={f['f']:f for c,xs in views.items() if c!='head' for f in xs}
            strong=[t for t,x in head.items() if t in other and all(abs(u['recorded_relative_step']-u['reconstruction_step'])>(2 if diag['unit']=='degrees' else 6) and u['median_native_displacement_px']>=3 and u['median_error_original_px']>3 and u['median_error_filtered_px']<u['median_error_original_px']*.55 for u in (x,other[t]))]
            if len(strong)>=3:
                coord='角度' if diag['unit']=='degrees' else '位移'
                physics+=f"。原片头部及腕部的光流都显示，{len(strong)} 个抽样帧间隔的实际运动与重建{coord}有偏差（例如 {min(strong)}→{min(strong)+1} 帧）"
        timing=B/'timing'/(k+'.json')
        if timing.is_file():
            events=load(timing)['events'];jumps=sum(e.get('anchor_over26_frames',0) for e in events)
            if jumps:
                physics+='。原轨迹所测表面点在 '+str(jumps)+' 个交互帧次的二阶位移超过 26 毫米/帧²。'
        driftfiles=sorted((B/'support_drift').glob('*/'+k+'.json'))
        if driftfiles:
            drift=load(driftfiles[-1]);actual=drift['actual']['position_mm'][2];rest=drift['no_hand']['position_mm'][2]
            physics+=f'。支撑对照在原接触起始帧测得，无手时物体偏离记录位置 {rest:g} 毫米，加入该候选手势后为 {actual:g} 毫米'
            if rest>=5:physics+='，起始支撑误差会影响整段拿持试验'
        forcefiles=sorted((B/'hand_forces').glob('*/'+k+'/result.json'))
        if forcefiles:
            held=load(forcefiles[-1])['trials']['hold-0.0']
            if held['contact_fraction']>=.90:
                physics+=f"。从候选手已闭合的帧单独释放物体，接触率 {100*held['contact_fraction']:g}%，最大姿态偏差 {held['max_carry_rotation_deg']:g}°"
        tests=sorted((B/'fixture_trials').glob('*/'+k+'.json'))
        if tests:
            models=[load(f) for f in tests];best=min(models,key=lambda t:(not t['trials']['conditional-0.65']['passed'],t['trials']['conditional-0.65']['max_carry_error_mm']+t['trials']['conditional-0.65']['max_carry_rotation_deg']*.6))
            cond=best['trials']['conditional-0.65'];complete=best['trials']['authored_mass-0.65'];w=best['witness']
            ref='当前录像' if q and best['worker']==q['worker'] else '另存的候选动作'
            physics+=f"。{ref}用资产质量 {best['authored_mass_kg']*1000:.0f} 克、假设接触摩擦系数 0.65 复测。闭手后释放的最大偏移 {cond['max_carry_error_mm']} 毫米、转角偏差 {cond['max_carry_rotation_deg']}°，从开场自由运动的全段试验{'通过' if complete['passed'] else '未通过'}。"
            if k.startswith('insert_the_flower'):
                physics+=f" 同场静止花瓶底比渲染桌面高 {(w['witness_height']-w['measured_table'])*1000:.1f} 毫米。"
        experiments=[a for a in pressure.values() if a['key']==k]
        if experiments:
            physics+='。另试 '+str(len(experiments))+' 组手指预紧与接近路径，其中 '+str(sum(bool(a['result']['passed']) for a in experiments))+' 组通过自由承重。'
        candidates=[]
        if not row['freeze']:
            for fn in (B/'scores').glob('overnight*/'+k+'.json'):
                variant=fn.parent.name
                if variant==v:continue
                cand=load(fn);remaining=reasons(k,cand)
                if not remaining:
                    candidates.append('成片待复看' if (B/'media'/variant/k/'video.json').is_file() else '候选通过几何检查，待成片')
            if not candidates and tested:candidates.append('已复算 '+str(len(tested))+' 版')
        candidates_detail=candidate_evidence(B,k,q) if not row['freeze'] and (reason or status=='动作已修，场景配对待核') else []
        for trial in candidates_detail:candidates.append(trial['claim'])
        result.append(dict(candidate_receipts=candidates_detail,source_geometry=origins.get(k,{}).get('origin',''),next_step='；'.join(dict.fromkeys(candidates)),key=k,name=row['name'],group=row['group'],episode=row['episode'],frames=row['frames'],status=status,frozen=bool(row['freeze']),version=v,worker=q['worker'] if q else row['worker'],visual=text,reasons=reason,physics=physics,attempts=tested,grips=list(dict.fromkeys(a['grip'] for a in row['events']))))
    return result
def main():
    records=log_status();atomic_text(B/'review.json',json.dumps(records,ensure_ascii=False,indent=2))
    h=html.escape
    lines=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>InternData-A1 逐任务校正</title><style>body{font:16px system-ui;max-width:1420px;margin:32px auto;padding:0 18px;color:#192d24}h2{margin:36px 0 8px}table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:left;vertical-align:top;border-bottom:1px solid #ccc}th{background:#eff4f0}a{color:#18533b}small{display:block;color:#556761}p{max-width:85ch}</style><h1>InternData-A1 逐任务校正</h1>',
    '<p>以 90 条发布变体为单位。前 8 条已锁定。点击任务名查看三视角录像。抽查帧来自每次交互的起始、中段和末段，几何测量覆盖完整接触窗。新版记录在两份网页核验完成后写入。</p>',
    '<p>本地更新 '+time.strftime('%Y-%m-%d %H:%M')+'。每项依次核对原片、解算人体、检查几何与接触、渲染两个机位，再发布复验结果。任务名打开三视角视频。配置链接下载该条姿态和机位。</p>',
    '<p>“重力支撑抽样”使用原始网格包围盒中心估计重心，计算摩擦系数 0.45、法向力总和上限为 8 倍物重时可平衡重力的抽样帧数。此项未模拟惯性、桌面支撑或整段自由运动。</p>',
    '<p>逐帧检查两手指间三角网格、指垫对向支撑、起动前接触、目标和桌面穿透、躯干避碰及关节限位。腕部世界坐标加速度 P99 超过 12 毫米/帧²或交互段相对物体超过 8 毫米/帧²时复查。对静态外相机、出画和不同接触法线单独说明。自由承重只记录和姿态文件校验值一致的试验。</p>',
    '<p>'+h(' · '.join(f'{k} {v} 项' for k,v in Counter(r['status'] for r in records).items()))+'</p>']
    activity=B/'status/activity.json'
    if activity.exists():
        lines.append('<p>远程作业最近状态　'+h('、'.join(load(activity)) or '本批求解已退出，继续核对回执与录像')+'</p>')
    if (B/'status/timebase.json').exists():
        stamps=load(B/'status/timebase.json')
        matched=sum(a.get('frames',[0,1])[0]==a.get('frames',[0,1])[1] and abs(a.get('parquet_duration',-2)-a.get('calibration_duration',-1))<.001 for a in stamps.values())
        lines.append('<p>'+str(matched)+' 条的帧数及首尾时长与原 episode 的 Parquet 时间戳相符。11 条 Franka 任务使用官方外部机位，部分能看见 Worker 肩背；对应画面仅能用于这个固定角度的复验。</p>')
    for group in dict.fromkeys(r['group'] for r in records):
        lines+=['<h2>'+h(group)+'</h2><table><tr><th>任务和事件</th><th>当前状态</th><th>第一与第三人称观察</th><th>物理证据</th></tr>']
        for r in records:
            if r['group']!=group:continue
            camera='官方固定外部机位（Franka）' if plan[r['key']]['view']=='aligned' else '官方头部机位'
            lines+=['<tr><td><a href="InternData-A1-90项操作对照-分享版.html#'+h(r['key'])+'">'+h(r['name'])+'</a>'+(' <a href="InternData-A1-逐任务IK/'+h(r['key'])+'.zip">IK</a>' if (D/'InternData-A1-逐任务IK'/(r['key']+'.zip')).is_file() else '')+'<small>'+h('、'.join(r['grips']))+'</small></td><td>'+h(r['status'])+'<small>'+h('、'.join(r['reasons']))+'</small><small>'+h(r['next_step'])+'</small></td><td><small>'+camera+'及固定正面</small>'+h(r['visual'])+'</td><td>'+h(r['physics'])+'<small>'+h(r['source_geometry'])+'</small></td></tr>']
        lines+=['</table>']
    p=D/'InternData-A1-逐任务校正进度.html';atomic_text(p,''.join(lines)+'</html>')
def atomic_text(path,value):
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
        f.write(value)
    os.replace(f.name,path)
if __name__=='__main__':main()
