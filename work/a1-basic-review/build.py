"""Build the offline Basic task viewer from published robot videos and verified Worker replays."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import sys
from publication import approved_pairs, approved_video

approvals = approved_pairs()

downloads = Path.home() / 'Downloads'
dataset = downloads / 'InternData-A1-按发布任务配对'
scratch = Path(tempfile.gettempdir()) / 'a1-basic-review'
scratch.mkdir(exist_ok=True)
families = json.loads((dataset / '来源与配置/论文任务对照.json').read_text())[32:66]
template = Path(__file__).resolve().parents[1] / 'a1-hoi-refinement/robot-review/review.html'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def timestamps(path):
    frames = json.loads(subprocess.check_output(['ffprobe', '-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',path]))['frames']
    return [f['best_effort_timestamp_time'] for f in frames]

def build(report):
    d = json.loads(report.read_text())
    key = d['published_leaf']
    family = next(i for i, f in enumerate(families) if re.search(f['release_pattern'],key,re.I))
    label = families[family]['label']
    for suffix, extra in [('_left_arm','左手'),('_right_arm','右手'),('_left_right','先左后右'),('_right_left','先右后左'),('_part1','分包 1'),('_part2','分包 2')]:
        if key.endswith(suffix):
            label += ' · ' + extra
    robot = scratch / (key+'.robot.mp4')
    if not robot.exists() or sha(robot) != d['published_video_sha256']:
        subprocess.run(['scp','-q','ego-data:'+d['original_camera_image_comparison']['video'],str(robot)],check=True)
    assert sha(robot)==d['published_video_sha256'],key
    human = dataset / 'Human-ego' / (key+'.mp4')
    assert sha(human)==d['ego_sha256'],key
    if key=='hang_the_cup_on_rack_left_arm':
        folder = dataset / '关节机构操作-动作连续性/三项真人动作与物理验证/cup'
        audit=json.loads((folder/'audit.json').read_text())
        assert audit['render']['source_trajectory_sha256']==d['trajectory_sha256']
        human=folder/'after.mp4'
        assert sha(human)==audit['sha256']['after.mp4']
    pts=timestamps(robot)
    assert len(pts)==d['source_frame_count'] and timestamps(human)==pts,key
    pair=scratch/(key+'.pair.mp4')
    panel='scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1'
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',robot,'-i',human,'-filter_complex',f'[0:v]{panel}[r];[1:v]{panel}[h];[r][h]hstack','-an','-c:v','libx264','-crf','20','-preset','veryfast','-threads','2','-movflags','+faststart',pair],check=True)
    assert timestamps(pair)==pts,key
    print('verified',key,len(pts),flush=True)
    return dict(key=key,name=label,family=family,episode=d['episode_index'],frames=len(pts),fps=round((len(pts)-1)/float(pts[-1])),trajectory_sha256=d['trajectory_sha256'],robot_sha256=sha(robot),ego_sha256=sha(human),pair_sha256=sha(pair),src=str(pair))

reports=[p for p in sorted((dataset/'核验').glob('*.json')) if '/basic_tasks/' in json.loads(p.read_text()).get('archive','')]
cache=scratch/'existing.json'
if '--reuse-verified' in sys.argv:
    evidence=json.loads(cache.read_text())
    assert all(sha(Path(r['src']))==r['pair_sha256'] for r in evidence)
    rows=evidence
else:
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=sorted(pool.map(build,reports),key=lambda r:(r['family'],r['key']))
    cache.write_text(json.dumps(rows,ensure_ascii=False))
extra=scratch/'additional.json'
if extra.exists():
    rows=sorted(rows+json.loads(extra.read_text()),key=lambda r:(r['family'],r['key']))
instructions_file=scratch/'published_instructions.json'
instructions=json.loads(instructions_file.read_text()) if instructions_file.exists() else {}
for report in reports:
    d=json.loads(report.read_text())
    instructions[d['published_leaf']]=d.get('instruction',[])
toothbrush_order={'store_the_toothbrushes_part1':'左手牙刷先放','store_the_toothbrushes_part2':'左手牙膏先放'}
for row in rows:
    if row['key'] in toothbrush_order:
        row['name']='收纳牙刷与牙膏 · '+toothbrush_order[row['key']]
    value=instructions.get(row['key'],[])
    row['instruction']=' / '.join(value) if isinstance(value,list) else value
    if row['key'] in {'collect_the_shoes','organize_the_alarm_clocks','sort_the_table_waste','organize_the_brushes'}:
        row['source_note']='发布指令与画面中的物体不一致，配对依据为原始运动记录'
aligned='--aligned' in sys.argv
if aligned:
    for row in rows:
        folder=scratch/'layout-aligned'/row['key']
        evidence=json.loads((folder/'evidence.json').read_text())
        pair=folder/'pair.mp4'
        assert evidence['projection']['fit_token']==evidence['render']['fit_token']
        assert evidence['pts_verified'] and evidence['render']['frames']==row['frames'] and sha(pair)==evidence['sha256']
        row['src']=str(pair)
        row['pair_sha256']=evidence['sha256']
        row.pop('ego_sha256',None)
        row['source_robot_video_sha256']=row.pop('robot_sha256')
        row['projection_check']=evidence['projection']
        if row.get('source_note','').startswith('机械臂来自'):row.pop('source_note')
(scratch/('aligned-rows.json' if aligned else 'rows.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
covered={r['family'] for r in rows}
reasons = {
    0: '机械臂原片能看到两个彩色目标坐标架。已匹配机器人关节记录，原记录的物体列表为空，缺少目标的逐帧位姿。',
    8: '两种用手顺序均已匹配到鸡蛋和蛋盒轨迹，原生产记录缺少能唯一识别蛋盒网格的资产编号。',
    9: '已查的发布片段含机器人运动，没有货架商品与购物车逐帧位姿。',
    10: '已取到食材轨迹，场景中部分随机干扰物仍缺少可核实的模型编号。',
    12: '已比较发布关节记录与现存长袖布料缓存，尚未找到逐帧匹配的网格。',
    25: '已匹配片段，场景仍缺少一份约 201 MB 的原始 USD 资产。',
    32: '找到左右手生产目录，尚未把二维码对象和其状态与发布片段逐帧对应。',
    33: '官方任务表列有此项，当前发布索引和生产目录尚未定位到对应片段。',
}
details = '<details><summary>复现范围与剩余任务</summary><p>每个按钮对应一个发布片段。两侧按原始时间戳同步。Worker 使用运动学重放，画面适合检查手型、遮挡与时序；接触力与无驱动物理成功尚待单独验证。</p><ul>'
for i,f in enumerate(families):
    if i not in covered:
        details += '<li><strong>'+f['label']+'</strong>　'+reasons[i]+'</li>'
details += '</ul>'
if not any(r['key']=='watering_plants_right_arm' for r in rows):
    details += '<p>浇花已收录左手。右手片段已重放，倾倒时前臂遮住壶柄，未通过手型可见性检查。抬盘已收录双块的两种先后顺序，三块及带碗变体的配置和场景仍需匹配。</p>'
details += '<p>同类任务下的按钮列出已核验的用手或操作顺序。页面沿用发布任务名称，单条 episode 执行的动作以录像为准。人手侧的光照、布料和部分场景材质为近似还原。</p><p><a style="color:#cee999" href="https://huggingface.co/datasets/InternRobotics/InternData-A1/tree/56450d831fff01a9091ccde5a8b68c103a775a60">Hugging Face 数据版本 56450d83</a></p></details>'
if {r['key'] for r in rows} != set(approvals) or len(rows) != len(approvals):
    raise ValueError('发布页任务清单与验收批次不一致。')
for r in rows:
    r['video']=base64.b64encode(approved_video(r, approvals)).decode()
    r.pop('src')
html=template.read_text().replace('InternData-A1</span>',f'A 基础操作 · {len(covered)} / 34 项 · {len(rows)} 条配对</span>').replace(" + ' 帧 · 30 fps'"," + ' 帧 · ' + row.fps + ' fps · 发布 episode ' + String(row.episode).padStart(6,'0')").replace('clip.currentTime * 30','clip.currentTime * rows[index].fps').replace('(next + 0.1) / 30','(next + 0.1) / rows[index].fps').replace('clip.src = row.src;',"""const previous = clip.getAttribute('src');
  clip.src = URL.createObjectURL(new Blob([Uint8Array.from(atob(row.video), c => c.charCodeAt(0))], {type:'video/mp4'}));
  if (previous) URL.revokeObjectURL(previous);""").replace('</main>',details+'</main>').replace('/*PAIR_DATA*/[]',json.dumps(rows,ensure_ascii=False,separators=(',',':')))
target=downloads/'InternData-A1-A基础操作-机械臂与人手对照.html'
tmp=target.with_suffix('.html.tmp')
html=html.replace('<figure>','<p id="instruction" lang="en" hidden></p><figure>').replace("byId('title').textContent = row.name;","byId('title').textContent = row.name; byId('instruction').textContent = row.instruction ? '发布指令　' + row.instruction : ''; byId('instruction').hidden = !row.instruction;")
html=html.replace("String(row.episode).padStart(6,'0');","String(row.episode).padStart(6,'0') + (row.source_note ? ' · ' + row.source_note : '');")
if aligned:
    html=html.replace('<h1>机械臂与 Human ego</h1>', '<h1>同一眼位下的机械臂与人手</h1>').replace('<span>机械臂</span><span>人手 · 第一人称</span>','<span>机械臂 · 原轨迹重渲</span><span>Worker · 第一人称</span>')
    html=html.replace('每个按钮对应一个发布片段。','两侧共用桌面、道具、固定眼位、镜头和照明，按同一发布片段重放。机械臂画面从 Worker 的眼位重新渲染。').replace('人手侧的光照、布料和部分场景材质为近似还原。','两侧的布料材质、部分背景纹理和照明为近似还原。')
tmp.write_text(html)
tmp.replace(target)
print(target, target.stat().st_size,flush=True)
