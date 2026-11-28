"""Index completed human episodes and review viewpoints for the private offline viewer."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from collections import Counter
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DOWNLOADS = Path.home() / 'Downloads'
DATA = DOWNLOADS / 'InternData-A1-按发布任务配对'
ART = Path.home() / 'Documents/Codex/artifacts'
SCRATCH = Path(tempfile.gettempdir()) / 'a1-basic-review'
GROUPS = ['基础操作 · 本轮', '基础操作 · 历史', '关节机构操作', '长程任务', '抓取与放置', '早期仿真与人物', 'RoboDojo']
LATEST, BASIC, ARTIC, LONG, PICK, EARLY, DOJO = GROUPS
EGO = ['Human ego']
PAIR = ['机械臂', 'Human ego']
THREE = PAIR + ['正面或全身']
FRONT = ['人体外部视角']


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def media_info(path):
    args = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=width,height,nb_frames,avg_frame_rate,duration,codec_name', '-of', 'json', str(path)]
    s = json.loads(subprocess.check_output(args))['streams'][0]
    return dict(frames=int(s['nb_frames']), fps=float(Fraction(s['avg_frame_rate'])),
                width=s['width'], height=s['height'], duration=float(s['duration']))


def scan(work, partial=False):
    entries = []
    aligned = load(SCRATCH / 'aligned-rows.json')
    basic_names = {x['key']: x['name'] for x in aligned}
    families = load(DATA / '来源与配置/论文任务对照.json')
    continuity = DATA / '关节机构操作-动作连续性'
    articulation = load(continuity / '机器人对照素材/配对核验.json')
    names = {r['key']: r['name'] for r in articulation}
    names.update(basic_names)
    names.update({'watering_plants_right_arm':'浇花 · 右手'})
    aliases = dict(cup='hang_the_cup_on_rack_left_arm', flower='insert_the_flower_in_vase_left_arm',
                   pen='insert_the_markpen_in_penholder_left_arm', stack='stack_the_boxes_left_right',
                   conveyor='pick_the_package_on_conveyor', mark_right='insert_the_markpen_in_penholder_right_arm',
                   tray_rl='stack_the_boxes_right_left', wine_right='pour_redwine_right_arm',
                   water_left='watering_plants_left_arm', water_r='watering_plants_right_arm')
    episodes = {}
    for p in (DATA / '核验').glob('*.json'):
        episodes[p.stem] = load(p).get('episode_index')
    for p in (ART / 'a1-coverage/delivery-buffer').glob('*/release-provenance.json'):
        k = Path(load(p)['archive']).name.removesuffix('.tar.gz')
        tag = p.parent.name
        aliases[tag] = k
        aliases.setdefault(re.sub(r'_(matched|tablefit|native|optical)$','',tag), k)
    for k in ['cup','drawer','knob']:
        aliases['three-'+k] = load(continuity / '三项真人动作与物理验证' / k / 'audit.json')['release_task']

    def canonical(tag):
        return aliases.get(tag,aliases.get(re.split(r'[-]|_matched|_native|_tablefit',tag)[0],tag))

    def name(k):
        if k in names:
            return names[k]
        for f in families:
            if re.search(f['release_pattern'], k, re.I):
                extra = []
                for word, text in [('left_arm','左手'),('right_arm','右手'),('_left_hearth','左灶'),('_right_hearth','右灶'),
                                   ('counterclockwise','逆时针'),('_clockwise','顺时针'),('_top','上层'),('_middle','中层'),('_bottom','下层')]:
                    if word in k:
                        extra.append(text)
                part = re.search(r'part(\d+)',k)
                if part:
                    extra.append('变体 '+part[1])
                return ' · '.join([f['label'],*extra])
        return k.replace('_',' ')

    def group(k):
        if k.startswith(('sort_the_rubbish','pack_in_objects','stack_a_beef')):
            return LONG
        if k.startswith('single_pick'):
            return PICK
        return BASIC

    def add(g,k,version,path,panels,**meta):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        entries.append(dict(group=g,key=k,name=meta.pop('name',name(k)),version=version,path=path,
                            panels=panels,origin=meta.pop('origin',path.name),**meta))

    metrics = load(work/'metrics.json')
    for r in aligned:
        k = r['key']
        folder = work/'new'/k
        if partial and not (folder/'checked.json').exists():
            continue
        v = load(folder/'checked.json')
        m = metrics[k]
        assert v['inputs']['worker.npz']==m['sha'] and v['inputs']['motion.npz']==m['motion_sha']
        assert r['frames']==v['frames'] and v['camera_matrix_delta']<1e-8 and v['background_mae_255']<=6
        p = folder/'pair.mp4'
        assert sha(p)==v['pair_sha256']
        if k=='insert_the_flower_in_vase_left_arm':
            version='桌高校正 · 抓握候选 001'
        else:
            version='本轮 Worker IK'
        parts=['诊断回放。物体沿发布轨迹运动。']
        if 'depth' in m:
            parts.append('网格检查记录到手部穿入 %.2f mm。'%m['depth'])
        if 'cloth' in m:
            parts.append('皮肤与布料相交深度 %.2f mm。'%m['cloth'])
        if 'opposed_skin_patches' in m['failed']:
            parts.append('尚未确认有足够的相对接触面。')
        if 'dynamic' in m:
            z=m['dynamic']
            parts.append('独立无驱动试验%s。抬升 %.1f mm（原轨迹 %.1f mm），搬运最大位置误差 %.1f mm、转角误差 %.2f°。'%
                         ('通过' if z['passed'] else '未通过',z['object_rise_mm'],m['reference_lift_mm'],z['max_carry_error_mm'],z['max_carry_rotation_deg']))
        else:
            parts.append('此版本缺少可核对的独立无驱动试验结果。')
        add(LATEST,k,version,p,PAIR,episode=r['episode'],instruction=r.get('instruction'),source_note=r.get('source_note'),
            marks=m['marks'],note=''.join(parts),origin='Isaac Sim 4.1 · 同场景固定眼位重渲 · '+k+' · Worker SHA-256 '+m['sha'],
            expected_frames=r['frames'])

    for filename,version in [('aligned-rows.json','同眼位配对'),('rows.json','发布机械臂与 Worker 配对')]:
        for r in load(SCRATCH/filename):
            p=Path(r['src'])
            if not p.exists() and partial: continue
            assert sha(p)==r['pair_sha256']
            add(group(r['key']),r['key'],version,p,PAIR,episode=r['episode'],instruction=r.get('instruction'),
                source_note=r.get('source_note'),origin=filename+' · '+r['key'])

    # The previous self-contained page embeds the last reviewed machine/human side-by-side for each articulated task.
    html=(DOWNLOADS/'InternData-A1-机械臂与人手对照-单文件.html').read_text()
    rows=json.JSONDecoder().raw_decode(html[html.index('const rows = ')+len('const rows = '):])[0]
    old=work/'embedded';old.mkdir(exist_ok=True)
    for r in rows:
        k=r['key'];p=old/(k+'.mp4')
        b=base64.b64decode(r['video'],validate=True)
        if not p.exists() or p.read_bytes()!=b:p.write_bytes(b)
        names[k]=r['name']
        add(ARTIC,k,'上一版检阅页 · 机械臂与人手',p,PAIR,origin='关节机构操作单文件检阅页 · '+k)
    for r in articulation:
        add(ARTIC,r['key'],'发布头部机位配对',continuity/r['pair'],PAIR,episode=r['episode'])
    for folder,label in [('关节机构操作/重建预览','重建初版'),('关节机构操作-HOI精修/视频','手物接触精修'),('关节机构操作-动作连续性/视频','连续性修正')]:
        for p in sorted((DATA/folder).glob('*.mp4')):
            is_side=p.stem=='打开笔记本-侧视'
            add(ARTIC,'open_the_laptop' if is_side else p.stem,label+(' · 侧视' if is_side else ''),
                p,['固定侧视'] if is_side else EGO,origin=folder+'/'+p.name)
    for p in sorted((DATA/'Human-ego').glob('*.mp4')):
        add(group(p.stem),p.stem,'发布任务转换 · 第一人称',p,EGO,episode=episodes.get(p.stem))
    for folder in ['基础操作-布料','基础操作-GenManip']:
        for p in (DATA/folder).glob('*/Human-ego.mp4'):
            add(BASIC,p.parent.name,folder.split('-')[-1]+' · 第一人称',p,EGO)
    for folder,label in [('门与盖片接触修正','接触面修正'),('肘腕稳定性','肘腕稳定性')]:
        panels={'litPair':PAIR,'机械臂同机位':PAIR,'机械臂头部与新版':PAIR,'机械臂头部':PAIR,'focusPair':['机械臂近景','人手近景'],
                '夹爪':['夹爪近景','人手近景'],'ego':EGO,'正面新':FRONT,'正面旧':FRONT,'手型放大':['手型局部']}
        for p in sorted((continuity/folder).glob('*/*.mp4')):
            if p.stem in panels and p.stem!='手型放大': 
                add(ARTIC,p.parent.name,label+' · '+p.stem,p,panels[p.stem])
    for p in sorted((continuity/'打开笔记本-拇指拨盖').glob('*.mp4')):
        panels={'Human-ego':EGO,'pair':PAIR,'litPair':PAIR,'focusPair':['机械臂近景','人手近景'],
                'side':['侧面'],'litSide':['侧面'],'固定侧视':['侧面'],'拇指侧近景':['拇指近景']}
        if p.stem in panels:add(ARTIC,'open_the_laptop','拇指拨盖 · '+p.stem,p,panels[p.stem])
    for p in sorted((continuity/'三项真人动作与物理验证').glob('*/*.mp4')):
        if p.stem not in ('before','after','unpowered'):continue
        k=aliases['three-'+p.parent.name]
        label={'before':'真人参考拟合前','after':'真人参考拟合后','unpowered':'独立无驱动试验'}[p.stem]
        add(ARTIC if p.parent.name!='cup' else BASIC,k,label,p,EGO if p.stem!='unpowered' else ['无驱动试验'])
    # Earlier delivered demonstrations. Side views here are independently selectable historical recordings.
    for folder,label in [('InternData-A1-Worker三视角','初次转换'),('InternData-A1-Worker接触抓取','接触抓取'),('InternData-A1-接触时序扩测','接触时序扩测')]:
        d=DOWNLOADS/folder
        for p in sorted(d.glob('[0-9][0-9]-*.mp4')):
            tag=(['stack','mark_right','tray_rl','wine_right','water_left'] if '扩测' in folder else ['cup','flower','pen','stack','conveyor'])
            k=canonical(tag[int(p.name[:2])-(0 if '扩测' in folder else 1)])
            add(group(k),k,label+' · 原三视角',p,THREE,origin=folder+'/'+p.name)
        for p in sorted((d/'Human-ego').glob('*.mp4')):
            if not re.match(r'^\d\d-',p.name):continue
            k=canonical(tag[int(p.name[:2])-(0 if '扩测' in folder else 1)])
            add(group(k),k,label+' · 第一人称',p,EGO,origin=folder+'/'+p.name)
    return entries, aliases, names, canonical, group, add


def historical(work, parts):
    entries,aliases,names,canonical,group,add=parts
    stages={'a1-worker-five':'五条回放','a1-worker-contact':'接触抓取','a1-contact-expansion':'接触时序',
            'a1-coverage':'覆盖扩展','a1-coverage-reach':'可达性','a1-coverage-optics':'机位修正',
            'a1-articulation':'最初重建','a1-hoi-refinement':'手物接触求解','a1-basic-review':'基础操作重放'}
    cameras=load(work/'cameras.json')
    def server_view(p,parts):
        stage,tag,*rest=parts
        view=FRONT if p.name=='front.mp4' else ['固定侧视'] if p.name=='Side.mp4' else EGO
        camera=cameras.get('/'.join(parts[:-1]),[None])[0]
        if camera=='front' and p.name=='ego.mp4':view=FRONT
        if stage=='a1-hoi-refinement':
            tag=parts[-2]
            k=aliases.get('three-'+tag.split('-')[0],tag.split('-')[0]) if 'three-task' in parts else tag.split('-')[0]
            g=BASIC if k.startswith('hang_the_cup') else ARTIC
        elif stage=='a1-articulation':
            k=parts[2] if tag=='superseded' else tag
            g=ARTIC
        else:
            k=canonical(tag)
            g=group(k)
        variant=tag
        if tag.startswith(k+'-'):
            variant=tag[len(k)+1:]
        if stage=='a1-articulation' and tag=='superseded':
            variant='早期存档 · '+parts[-2]
        if tag==k:variant=''
        elif tag in aliases and canonical(tag)==k:
            variant=tag if any(x in tag for x in ('matched','tablefit','native','optical')) else variant
        labels={'final':'定稿候选','continuous':'连续动作','contact':'接触修正','merged':'组合修正',
                'motion-polished':'动作平滑','balanced':'接触平衡','natural':'自然抓握','refined':'抓握细化',
                'stable-final':'关节稳定','stable-grasp':'抓握稳定','stable-front-final':'正面复核',
                'thumb-clear':'拇指避碰','thumb-lift':'拇指抬盖','thumb-entry':'拇指入缝',
                'surface-fit':'接触面拟合','clear-motion':'轨迹避碰'}
        version=' · '.join(v for v in (stages[stage],labels.get(variant,variant),view[0]) if v)
        add(g,k,version,p,view,origin='/'.join(parts))
    for p in sorted((work/'ali').rglob('*.mp4')):
        parts=p.relative_to(work/'ali').parts
        if parts[0] in stages:
            server_view(p,parts)
        elif parts[0]=='robodojo-human':
            sort='sort_dolls' in parts[1]
            k='sort_nesting_dolls_by_size' if sort else 'pick_place_run05'
            add(DOJO,k,parts[1]+' · '+('同步三视角' if 'front' in p.name else '第一人称'),p,THREE if 'front' in p.name else EGO,
                name='按大小排列套娃' if sort else '自建抓放采集',origin='/'.join(parts))
        else:
            add(EARLY,'stack_replay','新机器调试 · '+p.stem,p,THREE if 'front' in p.name else EGO,name='机械臂堆叠回放',origin='/'.join(parts))
    for p in sorted(ART.glob('a1-*/*/ego.mp4'))+sorted(ART.glob('a1-*/*/front.mp4')):
        stage=p.relative_to(ART).parts[0]
        if stage in stages:server_view(p,p.relative_to(ART).parts)
    for p in sorted((ART/'a1-coverage/delivery-buffer').glob('*/*.mp4')):
        if p.name not in ('front.mp4','ego.mp4'):continue
        k=canonical(p.parent.name);panel=FRONT if p.name=='front.mp4' else EGO
        add(group(k),k,'交付存档 · '+p.parent.name+' · '+panel[0],p,panel)
    for p in sorted((ART/'a1-articulation/earlier-variant-previews').rglob('*.mp4')):
        key='open_the_laptop' if p.stem.startswith('打开笔记本') else p.stem
        panel=['固定侧视'] if '侧视' in p.stem else EGO
        add(ARTIC,key,'早期变体 · '+panel[0],p,panel)
    for p in sorted((work/'vla').rglob('*.mp4')):
        add(EARLY,'dual_tray','原始手部渲染 · '+p.stem,p,EGO,name='双臂放块并抬盘',origin=str(p.relative_to(work/'vla')))
    archive_names={'human-stack-v3':'完整堆叠','human-natural-v4':'自然动作修正','human-scan-v5':'扫描手材质',
                   'human-scan-v6':'原生扫描手','anime-human-v1':'安柏','human-ik-v2':'人体 IK 优化',
                   'paired-human-ego':'Worker 初版','human41':'Worker 单手抓取','isaac41':'初版手部模型',
                   'isaac51-validation':'5.1 Gaussian','new-machine-validation':'新机器验证',
                   'task-pairs':'任务配对初版','task-pairs-camera-v2':'相机 v2','task-pairs-camera-v3':'相机 v3'}
    for p in sorted((REPO/'outputs').rglob('*.mp4')):
        parts=p.relative_to(REPO/'outputs').parts
        stage=parts[0];f=p.stem
        if stage not in archive_names or 'before-after' in f or not any(word in f for word in ('ego','human','amber','gaussian')):continue
        panel=THREE if ('robot-ego-front' in f or 'robot-ego-fullbody' in f) else PAIR if f in ('robot-human-synchronized','human-robot-pair') else FRONT if any(a in f for a in ['front','observer','third-person']) else EGO
        if f.startswith('native-gaussian'):panel=['Gaussian 渲染验证']
        if stage.startswith('task-pairs'):
            k=parts[1];n={'close_microwave':'关闭微波炉','hang_cup':'挂杯','insert_flower':'插花'}[k]
        elif stage=='human41':
            k='single_grasp';n='Worker 抓取回放'
        elif stage=='isaac51-validation':
            k='gaussian_grasp';n='Gaussian 抓取验证'
        elif stage=='isaac41':
            k='dual_tray';n='双臂放块并抬盘'
        else:
            k='stack_replay';n='机械臂堆叠回放'
        add(EARLY,k,archive_names[stage]+' · '+f,p,panel,name=n,origin='/'.join(parts))
    for fname in ('robot-human-synchronized.mp4','human-ego.mp4','robot-ego-front-full.mp4','robotdojo-ego-front-full.mp4'):
        p=DOWNLOADS/fname
        # Already indexed project deliveries remain the canonical source for identical bytes.
        if p.exists() and not any(sha(e['path'])==sha(p) for e in entries if e['path'].stat().st_size==p.stat().st_size):
            if fname.startswith('robotdojo'):
                add(DOJO,'archived_run','存档三视角',p,THREE,name='RoboDojo 存档回放')
            else:
                panels=THREE if 'front' in fname else PAIR if 'synchronized' in fname else EGO
                add(EARLY,'archived_run',fname,p,panels,name='早期本机回放')
    for p in [DOWNLOADS/'human-ego-and-astra-success.mp4',*sorted((ART/'robodojo-astra-ab-v4').rglob('human-ego-and-*.mp4'))]:
        if p.exists():
            replay='reproduced-robot' in p.name
            label='示范与成功轨迹重放' if replay else ('示范与 Astra 独立重跑' if 'fresh' in p.name else '示范与 Astra 成功轮')
            add(DOJO,'sort_nesting_dolls_by_size',label,p,['Human ego 示范','机械臂轨迹重放' if replay else 'Astra 机械臂'],name='按大小排列套娃')
    return entries


def build(work,dest,partial):
    entries=historical(work,scan(work,partial))
    paths={}
    rows=[]
    known={}
    for entry in entries:
        path=entry.pop('path')
        digest=sha(path)
        identity=(entry['group'],entry['key'],digest)
        if identity in known:continue
        known[identity]=True
        if digest not in paths:paths[digest]=path
        rows.append(dict(**entry,sha=digest))
    duplicate_titles=Counter((r['group'],r['key'],r['version']) for r in rows)
    for r in rows:
        if duplicate_titles[r['group'],r['key'],r['version']]>1:
            r['version']+=' · '+r['sha'][:6]
    with ThreadPoolExecutor(max_workers=5) as pool:
        media=dict(zip(paths,pool.map(media_info,paths.values())))
    for r in rows:
        r.update(media[r['sha']])
        if 'expected_frames' in r:
            assert r['expected_frames']==r['frames'] and r['fps']==30 and r['width']==1280 and r['height']==360,r['key']
            pts=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','csv=p=0',str(paths[r['sha']])],text=True)
            times=[float(t.split(',')[0]) for t in pts.splitlines() if t and t.split(',')[0]]
            assert len(times)==r['frames'] and all(abs(t-i/30)<.000002 for i,t in enumerate(times)),r['key']
    # The selected clip is physically first in the file so playback is available during parsing.
    default=next((r for r in rows if r['group']==LATEST and r['key']=='insert_the_flower_in_vase_left_arm'),rows[0])
    ordered=list(dict.fromkeys([default['sha'],*paths]))
    ids={h:i for i,h in enumerate(ordered)}
    for r in rows:r['media']=ids[r['sha']]
    active_groups=[g for g in GROUPS if any(r['group']==g for r in rows)]
    template=(HERE/'index.html').read_text()
    def js(obj):return json.dumps(obj,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    pre,post=template.replace('/*ROWS*/[]',js(rows)).replace('/*GROUPS*/[]',js(active_groups)).split('<!--MEDIA-->')
    with dest.open('wb') as f:
        f.write(pre.encode())
        for i,h in enumerate(ordered):
            payload=paths[h].read_bytes()
            assert hashlib.sha256(payload).hexdigest()==h
            f.write(b'<script type="application/octet-stream">')
            f.write(base64.b64encode(payload))
            f.write(('</script><script>receive('+str(i)+')</script>\n').encode())
        f.write(post.encode())
    (work/'catalog.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print(len(rows),'entries;',len(paths),'unique videos;',dest.stat().st_size,'bytes',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--partial',action='store_true',help='Build a private UI test file while renders run')
    args=parser.parse_args()
    build(args.work,args.output,args.partial)
