"""Assemble the review from the measured signals and the three-view visual notes."""
import base64
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

work = Path(__file__).resolve().parent
root = Path.home() / 'Documents/Codex/artifacts/a1-grasp-audit'
source = root.parent / 'a1-three-view-review'
downloads = Path.home() / 'Downloads'
title = 'InternData-A1-90项三视角质检'
viewer = 'InternData-A1-三视角同步审阅.html'


def read(path):
    return json.loads(path.read_text())


def spans(mask, frames, length):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[int(frames[a]), int(frames[b-1])] for a, b in zip(changes[::2], changes[1::2]) if b-a >= length]


def build(entry, n, observation, index, video_path=None):
    key = entry['key']
    def measurement(folder):
        return read(root / folder / (key + '.json'))
    geo = measurement('result')
    timing = measurement('onsets')
    rgb = measurement('rgb')
    body = measurement('body')
    table = measurement('tablemesh')
    housing = measurement('housing')['events'] if (root/'housing'/(key+'.json')).exists() else [{} for _ in timing]
    joints = np.load(root/'arm'/(key+'.npz'))
    settings = entry['config']['interaction_windows']
    assert len(settings) == len(timing) == len(rgb) == len(geo['events']) == len(housing)
    assert geo['hash'] == entry['config']['motion']['sha256']
    assert hashlib.sha256((video_path or source/'videos'/(key+'.mp4')).read_bytes()).hexdigest() == index[key]['sha256']
    assert 'error' not in table
    items = []
    def record(tag, text, ranges, level='不通过'):
        if ranges:
            assert all(0 <= a <= b < entry['frames'] for a,b in ranges)
            items.append(dict(tag=tag, reason=text, ranges=ranges, status=level))
    vf, note = observation.split(' ', 1)
    vf = int(vf)
    if entry['recorded_view'] == 'aligned':
        record('外部机位', '中栏可见人物侧身或背部，无法作为眼位演示。', [[vf,vf]])
    if n in (35,79):
        record('遮挡操作区','中栏出现大片衣物或拉长尖片，覆盖操作区。',[[vf,vf]])
    if n in (50,54):
        record('操作出画','中栏只拍到操作手或机身的一角，无法辨认握持。',[[vf,vf]])
    if n == 89:
        record('配对外观','机械臂栏的桌面外观与 Worker 场景显著不同，需回查源场景材质及背景。',[[vf,vf]],'待复核')
    for segment,d in body.items():
        if not d['ranges']: continue
        side = '左' if segment[0]=='L' else '右'
        part = '手' if segment.endswith('hand') else '前臂'
        critical = d['peak'] >= 35 and any(a <= d['frame'] <= b for a,b in d['ranges'])
        record('身体自碰',f"{side}{part}进入躯干包络，峰值 {d['peak']:.1f} mm（F{d['frame']}）。",d['ranges'],'不通过' if critical else '待复核')
    for s,rs in table.items():
        record('穿桌面',('左手' if s=='L' else '右手')+'穿越桌面，有限桌面范围和实际显示网格均有交叉。',rs)
    for j,(ev,on,vis,hs,raw) in enumerate(zip(geo['events'],timing,rgb,housing,settings)):
        assert 'error' not in ev and 'error' not in hs
        s = ev['side']
        hand = '左手' if s=='L' else '右手'
        prefix = f"{hand} · {ev['obj']} · "
        cloth = 'vertex' in raw
        record('布面相交' if cloth else '穿目标物',prefix+('手部边穿过记录布面，未估算布厚。' if cloth else '手部网格多条边持续穿过目标表面，超过本轮容差。'),ev['penetr'])
        record('穿机构外壳',prefix+'手部多条边穿过静态机身或柜体。',hs.get('ranges',[]))
        record('操作出画',prefix+'五个指垫中心均在中栏画外至少 12 像素。',vis['outside'])
        record('遮挡操作区',prefix+'臂段挡在指垫前，投影位置的成片像素也呈袖色。',vis['sleeve'])
        for x in on.get('early_metrics',[]):
            dx,dy,dz=x['delta_xyz_mm']
            record('物体先动',prefix+f"两手中较近的一只仍至少相隔 {x['min_both_hands_mm']:.1f} mm；目标参考点相对区间前五帧水平位移 {np.hypot(dx,dy):.1f} mm、垂直位移 {dz:+.1f} mm。",[x['range']])
        ids = np.arange(ev['b'],ev['end'])
        inn=joints[s+'in'][ids]; cross=joints[s+'cross'][ids]; bend=joints[s+'bend'][ids]
        strong=spans((inn>=75)&(cross>0)&(bend>30), ids, 6)
        if strong:
            record('手肘内拐',prefix+'弯肘向内偏离肩腕连线至少 75 mm，肘越过身体中线。',strong)
        elif ev['elbow']:
            record('手肘内拐',prefix+'肘向内偏离肩腕连线超过 45 mm。'+('正面姿势同时出现明显内扣。' if n in (13,86) else '跨身操作也可能形成该姿势，需复核。'),ev['elbow'],'不通过' if n in (13,86) else '待复核')
        if on['notes']:
            record('起动归因',prefix+on['notes']+'。',[on.get('motion_run') or [ev['b'],ev['end']-1]],'待复核')
        if on.get('one') and not cloth and (entry['cat']!='关节机构操作' or key.startswith(('pull','rotate')) or ev['obj']=='food'):
            record('握持支撑',prefix+'运动起段未测到两根不同手指同时靠近 8 mm 以内，掌面或其他支撑需单查。',on['one'],'待复核')
        if ev['out'] and not vis['outside']:
            record('画面边缘',prefix+'五个指垫中心暂时都在画面外，边缘仍可能露出部分手指。',ev['out'],'待复核')
    status = '不通过' if any(i['status']=='不通过' for i in items) else ('待复核' if items else '通过')
    return dict(id=n,key=key,name=entry['name'],cat=entry['cat'],episode=entry['episode'],frames=entry['frames'],windows=len(settings),status=status,visual=note,frame=vf,issues=items,video_sha256=index[key]['sha256'],worker_sha256=geo['hash'],view=entry['recorded_view'])


if __name__=='__main__':
    entries=read(source/'entries.json')
    notes=(work/'visual.txt').read_text().splitlines()
    assert len(entries)==len(notes)==90
    index=read(source/'index.json')
    rows=[build(e,i,n,index) for i,(e,n) in enumerate(zip(entries,notes),1)]
    report=dict(fps=30,frame_base=0,tasks=rows)
    json_text=json.dumps(report,ensure_ascii=False,separators=(',',':'))
    (downloads/(title+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
    pictures={}
    for r in rows:
        pictures[r['key']]=base64.b64encode((root/'tiles'/(r['key']+'.jpg')).read_bytes()).decode()
    html=(work/'report.html').read_text().replace('__DATA__',json_text).replace('__PICTURES__',json.dumps(pictures,separators=(',',':')))
    (downloads/(title+'.html')).write_text(html)
    print('status',Counter(r['status'] for r in rows),'windows',sum(r['windows'] for r in rows),'frames',sum(r['frames'] for r in rows))
    for status in ['不通过','待复核','通过']:
        print(status,Counter(tag for r in rows for tag in {i['tag'] for i in r['issues'] if i['status']==status}))
        print([(r['id'],r['name']) for r in rows if r['status']==status] if status!='不通过' else '')
