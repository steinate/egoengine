"""Summarize measured improvements in unreleased solver outputs separately from the displayed video."""
from pathlib import Path
import json

def load(p):return json.loads(p.read_text())
def evidence(root,k,display):
    rows=[]
    def read_group(family,version):
        f=root/family/version/(k+'.json')
        return load(f) if f.is_file() else {}
    if k=='open_the_trashcan':
        for version in ('overnight_visible_elbow','overnight_bounded_body'):
            r=read_group('lid_gravity',version)
            if r and r.get('measured_mass') and r['tests'][0]['passed']:
                t=r['tests'][0];c=r['tests'][-1]
                rows.append(dict(variant=version,worker=r['worker'],claim=f"原资产桶盖质量 {t['mass_kg']*1000:.0f} 克。关闭驱动后手指将桶盖抬起 {t['final_deg']}°，原角度 {t['reference_deg']}°，移开手后为 {c['final_deg']}°。固定正面可见抬盖，官方侧机位的袖口仍遮住接触。"))
                break
    if k=='stack_the_boxes_left_right':
        version='overnight_block_transfer'
        episodes={}
        for receipt in sorted((root/'airborne'/version/k).glob('*/authored_mass.json')):
            case=load(receipt);family=load(receipt.with_name('meta.json'))
            if case['worker']!=family['worker']:continue
            episodes[case['object'],tuple(family['frames'])]=case
        good=[c for c in episodes.values() if all(t['passed'] for t in c['trials'].values()) and not c['no_hand']['passed']]
        if len(good)==3 and len({c['worker'] for c in good})==1:
            worst=max(t['max_carry_error_mm'] for c in good for t in c['trials'].values())
            rows.append(dict(variant=version,worker=good[0]['worker'],claim=f"候选中两次单手取块（各 100 克）和一次双手抬同一只盘（200 克）均在两档摩擦下通过离桌无驱动试验；移开手后三段均掉落。最大平移偏差 {worst:.2f} 毫米。托盘出现 {max(t['peak_normal_per_contact_N'] for c in good for t in c['trials'].values()):.0f} N 单点冲击，手物重叠和碰桌仍须修正，仅能确认轨迹跟随。"))
        version='overnight_loaded_tray';p=root/'airborne'/version/k/'1/loaded-trial.json'
        if p.exists():
            rec=load(p);t=rec['trials']['nominal'];peak=t['tray']['peak_normal_per_contact_N'];err=max(a['max_rotation_error_deg'] for a in t['blocks'].values())
            rows.append(dict(variant=version,worker=rec['worker'],claim=f"两块各 100 克的方块和 200 克的托盘同时解除驱动。两块都留在盘中，名义摩擦下盘抬升 {t['tray']['object_rise_mm']:.1f} 毫米，最大单点力降到 {peak:.1f} N。单块最大转角偏差 {err:.1f}°，超过 20° 限值，仍待修。"))
        version='overnight_tray_robust';p=root/'airborne'/version/k/'1/loaded-trial.json'
        if p.exists():
            rec=load(p);tests=rec['trials'];strong=tests['nominal'];weak=tests['reduced_friction']
            if strong['passed'] and weak['passed'] and not tests['free_fall']['passed']:
                errors=[max(v['max_rotation_error_deg'] for v in test['blocks'].values()) for test in (strong,weak)]
                rows.append(dict(variant=version,worker=rec['worker'],claim=f"把左右手分别沿托盘材料坐标调整几毫米后，从实际蒙皮重新提取碰撞体。两块各 100 克的方块和 200 克托盘同时自由运动，摩擦 0.65、0.45 两组均通过。方块最大转角偏差分别为 {errors[0]:.1f}° 和 {errors[1]:.1f}°，撤手后三体均掉落。此结论限于离桌抬盘区间，整条的手指及桌面仍有相交。"))
    trials=[]
    for path in (root/'native_fixture_trials').glob('*/'+k+'.json'):
        r=load(path);t=r['trials'];trials.append((t['hold-0.65']['max_carry_error_mm'],r))
    if trials:
        rec=min(trials,key=lambda t:t[0])[1];t=rec['trials'];hold=t['hold-0.65'];full=t['full-0.65']
        rows.append(dict(variant=rec['variant'],worker=rec['inputs']['worker'],claim=f"已从 Isaac Sim 4.1 重新提取物体和固定器具的原生凸碰撞体，以原资产质量 {1000*rec['authored_mass_kg']:.0f} 克在 MuJoCo 中复测。本次 {len(trials)} 个动作中，名义摩擦下离桌位置误差最小的一版，离桌阶段{'通过' if hold['passed'] else '未通过'}，从初始状态开始的全程试验{'通过' if full['passed'] else '未通过'}。"))
    v='overnight_native_unloaded'
    path=root/'isaac_free'/v/k/'result.json'
    if path.is_file():
        rec=load(path);tr={row['case']:row for row in rec['tests']};native=read_group('native_fixture_trials',v);geometry=read_group('scores',v)
        if native and geometry and native['inputs']['worker']==geometry['worker']==rec['worker']:
            a=native['trials']['hold-0.65'];h=tr['transport'];full=tr['full']
            rows.append(dict(variant=v,worker=rec['worker'],claim=f"从真实 Worker 蒙皮重新检查接近与松手，已消除原来的六帧指间交叉。20 克花枝的离桌段在限力 MuJoCo 中偏差 {a['max_carry_error_mm']:.2f} 毫米、{a['max_carry_rotation_deg']:.2f}°。独立 Isaac Sim 4.1 PhysX 检查使用同一组原生凸碰撞体、240 Hz 运动指段，平移偏差 {h['carry_mm']:.2f} 毫米，转角偏差 {h['carry_deg']:.2f}°；全程从桌面起抓的位置偏差达到 {full['carry_mm']:.0f} 毫米。官方机位末段看不到指尖，正面可见，候选暂缓。"))
    if k=='open_the_microwave_left_arm':
        p=root/'timing'/(k+'.json')
        if p.is_file():
            t=load(p);e=t['events'][0];rows.append(dict(variant='记录动作',worker=t['source_worker'],claim=f"源门扇在第 243–253 帧反复改变转向，原接触点最大帧间二阶位移 {e['anchor_accel_max']:.1f} 毫米。固定住原接触点的手会跟着抖，正在验证可在原门框上滑动的接触。"))
    if k=='close_the_microwave_right_arm':
        version='overnight_unloaded_detour';w=read_group('appliance_witness',version);b=read_group('appliance_witness','overnight_hinge_impedance');t=read_group('door_pressure',version)
        if w.get('worker')==t.get('worker') and w and b:
            a=t['trials']['0.35-1'];before=len(b['intersections']['R']);after=len(w['intersections']['R'])
            rows.append(dict(variant=version,worker=w['worker'],claim=f"用其余任务的同侧垂臂姿态重新解接近与收手，壳体与手部相交从 {before} 帧降至 {after} 帧；假定 350 克门扇时手可无驱动推门 {a['final_deg']}°，参照 {a['signal_deg']}°。机壳、桌面和人体限位尚未全部通过。"))
    if 'hearth' in k and (root/'registered_scene'/k/'registration.json').exists():
        reg=load(root/'registered_scene'/k/'registration.json')
        if 'common_registration' in reg:
            version=next((v for v in ('overnight_smooth_stove','overnight_side_stance','overnight_side_knob','overnight_stove_unloaded','overnight_stove_stance') if read_group('knob_skin',v)), 'overnight_matched_stove');rec=read_group('knob_skin',version)
            if rec:
                t=rec['trials']['1000-0.65-hand1']
                rows.append(dict(variant=version,worker=rec['worker'],claim=f"已根据头部和腕部录像核对双炉头、方形炉架、旋钮突棱及点火标记。两侧来源网格相同，使用共同静态配准，原关节轨迹保留。新资产上的无驱动转角为 {t['final_deg']}°，原记录 {rec['reference_deg']}°，接触前先转 {t['precontact_peak_deg']}°，可在官方机位与正面对照中检查指腹和袖口。"))
    if k.startswith('fold_'):
        version='overnight_cloth_folds';w=read_group('cloth_witness',version);relative=read_group('cloth_relative',version)
        if relative.get('worker') and w.get('worker')==relative['worker']:
            seams=[e['seam'] for e in relative['events'] if e.get('seam')]
            if seams:rows.append(dict(variant=version,worker=w['worker'],claim=f"已按 {len(seams)} 段运动中的实际接缝求解指尖捏持，并用整件衣物逐帧测交。仍有多层布面穿手，候选录像暂缓。"))
        version='overnight_sheet_projection'; w=read_group('cloth_witness',version); ref=read_group('cloth_witness','overnight_cloth_folds')
        if w.get('worker') and ref.get('worker') and len(w['events'])==len(ref['events']):
            changes='、'.join(f"{len(before)}→{len(after)}" for before,after in zip(ref['events'],w['events']))
            rows.append(dict(variant=version,worker=w['worker'],claim=f"使用整件布料逐帧三角形和原生手部蒙皮复核。按操作段，布面距手网格边缘超过 0.65 毫米的相交帧数为 {changes}。"))
        version='overnight_cloth_orbit';w=read_group('cloth_witness',version);base=read_group('cloth_witness','overnight_sheet_projection')
        if w and base:
            changes='、'.join(f"{len(g)}→{len(h)}" for g,h in zip(base['events'],w['events']))
            rows.append(dict(variant=version,worker=w['worker'],claim=f"在选中接缝上，保留两枚对向指垫并搜索掌部绕捏合轴的方向。三角形边缘深度超过 0.65 毫米的相交帧分别为 {changes}，多层衣物仍有相交。"))
    if k.startswith('fold_'):
        version='overnight_local_seam';w=read_group('cloth_witness',version);s=read_group('scores',version)
        if w and s and w['worker']==s['worker']:
            spans='、'.join(str(len(e)) for e in w['events'])
            rows.append(dict(variant=version,worker=w['worker'],claim=f"逐帧用完整衣料三角面与原生蒙皮边相交复核，局部调整捏合轴后的各段相交帧数为 {spans}（边内深度阈值 0.65 毫米）。仍待处理"+"、".join(s['geometry_reasons'])+"，未发布。"))
    scores=[read_group('scores',v) for v in ('overnight_unloaded_bounds','overnight_girdle_trajectory','overnight_skinned_elbow','overnight_material_stance')]
    for s in scores:
        if not s or not display or s['worker']==display['worker']:continue
        for side in ('L','R'):
            key=side+'forearm';before=display['body'][key]['min_mm'];after=s['body'][key]['min_mm']
            if before<-22 and after-before>30 and after>-22:
                t='左' if side=='L' else '右';claim=f"{t}前臂相对躯干的最小间隙由 {before:.1f} 毫米改善至 {after:.1f} 毫米。"
                flags=list(s.get('geometry_reasons',[]));holds=root/'visual-holds.json'
                if holds.is_file():flags.extend(load(holds).get(k,{}).get(s['worker'],[]))
                if flags:claim+='候选仍需处理'+'、'.join(flags)+'。'
                else:claim+='候选另行复验最终接触与成片。'
                rows.append(dict(variant=s['variant'],worker=s['worker'],claim=claim))
                break
        else:continue
        break
    if k=='organize_the_colorful_cups':
        version='overnight_material_stance';ev=read_group('parts',version)
        if ev.get('events'):
            vals=[f"{r['witness_frames']}/{r['frames']}" for r in ev['events'] if 'witness_frames' in r]
            if vals:rows.append(dict(variant=version,worker=ev['worker'],claim="候选的两次杯把抓持逐帧命中分别为 "+'、'.join(vals)+"。右臂避碰与桌面间隙尚未同时通过。"))
    if k.startswith('push_the_storagefurniture') and k!='push_the_storagefurniture_left_arm_bottom':
        version=next((v for v in ('overnight_drawer_finish','overnight_beam_push') if read_group('drawer_free',v)),'overnight_beam_push');rec=read_group('drawer_free',version)
        if not rec:version='overnight_slider_pad_sharing';rec=read_group('drawer_free',version)
        if not rec:version='overnight_surface_servo';rec=read_group('drawer_free',version)
        if rec:
            t=rec['trials']['0.9-1'];rows.append(dict(variant=version,worker=rec['worker'],claim=f"关闭抽屉驱动后移动 {t['final_mm']} 毫米，重建参照 {t['reference_mm']} 毫米。至少两枚指垫贴近前板 {t['frames_two_front_pads']}/{t['window_frames']} 帧。"))
    return rows
