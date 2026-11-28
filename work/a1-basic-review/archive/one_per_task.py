"""Select one existing Human ego per released simulation variant and index outstanding work."""
from collections import defaultdict, Counter
from pathlib import Path
import base64
import hashlib
import json
import mmap
import os
import re
import shutil
import subprocess
import tempfile

D = Path.home() / 'Downloads'
DATA = D / 'InternData-A1-按发布任务配对'
SOURCES = DATA / '来源与配置'
DEST = DATA / '逐任务检阅'
ARCHIVE = D / 'InternData-A1-A基础操作-机械臂与人手对照.html'
ART = Path.home() / 'Documents/Codex/artifacts/a1-articulation/earlier-variant-previews/逐条核验'
GROUPS = {'关节机构操作', '基础操作 · 本轮', '基础操作 · 历史', '长程任务', '抓取与放置'}
CATEGORIES = {'articulation_tasks':'关节机构', 'basic_tasks':'基础操作', 'long_horizon_tasks':'长程', 'pick_and_place_tasks':'抓放'}


def read(p):
    return json.loads(p.read_bytes())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def canonical_rows():
    coverage = read(SOURCES/'任务覆盖.json')
    rows = []
    for row in coverage:
        archives=row['archives']
        names=sorted({Path(p).name.removesuffix('.tar.gz') for p in archives})
        # Distinct native microwave geometry in the release's task labels (gr and im).
        if row['key'] in {op+'_the_microwave_'+side+'_arm' for op in ('open','close') for side in ('left','right')}:
            for name in names:
                subset=[p for p in archives if Path(p).name==name+'.tar.gz']
                matches=[v for v in row['matched_updated_raw_candidates'] if Path(v['table']).parent.name==name]
                rows.append(dict(**{**row,'key':name,'archives':subset,'matched_updated_raw_candidates':matches},catalog_key=row['key']))
        else:
            rows.append(dict(**row,catalog_key=row['key']))
    return rows


def provenance(k):
    for path in [DATA/'关节机构操作/逐条核验'/k/'delivery.json', ART/k/'delivery.json', DATA/'核验'/(k+'.json')]:
        if path.exists():
            info=read(path)
            return info.get('archive'), info.get('episode',info.get('episode_index')),str(path)
    for dirname in ['基础操作-布料','基础操作-GenManip']:
        p=DATA/dirname/k/'核验.json'
        if p.exists():
            info=read(p)['source'];return info.get('parquet'),info.get('episode'),str(p)
    return None,None,None


def choose(candidates):
    def score(v):
        prefs=['肘腕稳定性 · ego','拇指拨盖 · Human-ego','真人参考拟合后','发布任务转换 · 第一人称',
               '连续性修正','手物接触精修','基础操作重放 · Human ego','重建初版','最初重建 · Human ego']
        return (0 if v['group']=='基础操作 · 本轮' else 1, prefs.index(v['version']) if v['version'] in prefs else 999, v['media'])
    return min(candidates,key=score)


def display_page(catalog, records, unique):
    # Reuse the archive player and keyboard navigation with one embedded movie per task.
    import html
    templ=Path(__file__).with_name('index.html').read_text()
    cats=[c for c in CATEGORIES.values() if any(v['group']==c for v in catalog)]
    cats+=['来源待核'] if any(v['group']=='来源待核' for v in catalog) else []
    def js(x):
        return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    tmpl=templ.replace('/*ROWS*/[]',js(catalog)).replace('/*GROUPS*/[]',js(cats))
    tmpl=tmpl.replace('<h1>机械臂与 Human ego</h1>','<h1>InternData-A1 · 每项一条 Human ego</h1>')
    gaps=[r for r in records if r['status']!='已复用']
    gap_html=''.join('<li><code>'+html.escape(r['key'])+'</code>　'+html.escape(r['reason'])+'</li>' for r in gaps)
    tmpl=tmpl.replace('</header>','</header><details><summary>查看待补任务和来源缺口（'+str(len(gaps))+' 项）</summary><ol>'+gap_html+'</ol></details>')
    pre,post=tmpl.split('<!--MEDIA-->')
    output=DEST/'每项一条-Human-Ego.html'
    tmp=output.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(pre.encode())
        for i,p in enumerate(unique):
            f.write(b'<script type="application/octet-stream">')
            f.write(base64.b64encode(p.read_bytes()));f.write(f'</script><script>receive({i})</script>\n'.encode())
        f.write(post.encode())
    tmp.replace(output)


def build():
    DEST.mkdir(parents=True,exist_ok=True)
    publication=read(SOURCES/'Hugging-Face-发布路径.json')
    paths={x['path']:x for x in publication['sim']}
    local={}
    for p in [DATA/'核验',ART]:
        if p.is_dir():
            for f in p.glob('*/delivery.json'):
                local[f.parent.name]=read(f)
    with ARCHIVE.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as archive:
        start=archive.find(b'const rows=')+len('const rows=')
        end=archive.find(b', groups=',start)
        videos=json.loads(archive[start:end])
        ranges=[m.span(1) for m in re.finditer(br'<script type="application/octet-stream">([A-Za-z0-9+/=]+)</script>',archive)]
        assert max(v['media'] for v in videos)<len(ranges)
        candidates=defaultdict(list)
        for v in videos:
            if v['group'] in GROUPS and (v['panels']==['Human ego'] or v['group']=='基础操作 · 本轮'):
                candidates[v['key']].append(v)
        records=[]; catalog=[]; embedded=[]
        for row in canonical_rows():
            k=row['key']; names={Path(p).name.removesuffix('.tar.gz') for p in row['archives']}
            hits=[v for n in names|{k} for v in candidates.get(n,[])]
            if k=='organize_the_colorful_cups':
                hits+=candidates.get('organize_colorful_cups',[])
            raw=row.get('matched_updated_raw_candidates',[])
            record=dict(key=k,review_key=row['catalog_key'],category=row['category'],archives=row['archives'],revision=publication['revision'],
                        candidates=raw,configs=row['candidate_source_configs'])
            records.append(record)
            if not hits:
                record.update(status='待生成',reason=('已匹配发布轨迹，需核验场景并求解 Worker。' if raw else row['status']))
                continue
            chosen=choose(hits); ak=chosen['key']
            source,ep,evidence=provenance(ak)
            if ak=='watering_plants_right_arm' and source is None:
                f=Path.home()/'Documents/Codex/artifacts/a1-coverage/delivery-buffer/water_r/release-provenance.json'
                if f.exists():
                    info=read(f);source,ep,evidence=info['archive'],info['episode_index'],str(f)
            category=CATEGORIES[row['category']]
            reason=''
            if source not in row['archives']:
                if source and '/release-samples/' in source:
                    expected='sim_updated/'+row['category']+'/lift2/'+ak+'.tar.gz'
                    if expected in row['archives']:source=expected
                if source and '/unzip/basic_lift2/' in source:
                    same=[p for p in row['archives'] if '/lift2/' in p and paths[p]['archive_name']==ak]
                    if same:
                        reason='已对应生产机的 Lift2 解包记录，尚未验证与发布归档成员的字节或轨迹一致。'
                    else:
                        reason='生产片来自 Lift2 解包目录，发布索引缺少同名 Lift2 归档。'
                if source not in row['archives'] and not reason:reason='尚未将该片源定位到此版本的发布归档。'
            status='来源待核' if reason else '已复用'
            out=DEST/'视频'/category/(k+'.mp4');out.parent.mkdir(parents=True,exist_ok=True)
            lo,hi=ranges[chosen['media']];b=base64.b64decode(archive[lo:hi],validate=True)
            assert digest(b)==chosen['sha'],k
            cropped=chosen['group']=='基础操作 · 本轮'
            if cropped:
                with tempfile.TemporaryDirectory(dir=DEST) as td:
                    p=Path(td)/'pair.mp4';p.write_bytes(b);tmp=p.with_name('eye.mp4')
                    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(p),'-map','0:v:0','-vf','crop=640:360:640:0','-c:v','libx264','-profile:v','high','-preset','veryfast','-crf','12','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True)
                    def timestamps(path):
                        res=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)])
                        return [v['best_effort_timestamp_time'] for v in json.loads(res)['frames']]
                    assert timestamps(p)==timestamps(tmp),k
                    stats=Path(td)/'ssim'
                    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(p),'-i',str(tmp),'-lavfi','[0:v]crop=640:360:640:0[right];[right][1:v]ssim=stats_file='+str(stats),'-f','null','-'],check=True)
                    values=[float(x) for x in re.findall(r'All:([0-9.]+)',stats.read_text())]
                    assert len(values)==chosen['frames'] and min(values)>.97,(k,min(values))
                    record['min_frame_ssim']=min(values)
                    b=tmp.read_bytes()
            if not out.exists() or digest(out.read_bytes())!=digest(b):
                temp=out.with_suffix('.tmp');temp.write_bytes(b);temp.replace(out)
            qp=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames','-select_streams','v:0','-of','json',str(out)]))['streams'][0]
            assert int(qp['nb_frames'])==chosen['frames'] and (not cropped or (qp['width'],qp['height'])==(640,360))
            record.update(status=status,reason=reason,video=str(out.relative_to(DEST)),sha256=digest(b),source=source,
                          evidence=evidence,episode=ep if ep is not None else chosen.get('episode'),frames=chosen['frames'],
                          input_sha256=chosen['sha'],source_video_key=ak,method='提取人手侧，逐帧核对结构相似度和时间戳' if cropped else '原片复用')
            catalog.append({**chosen,'key':k,'group':category if not reason else '来源待核','video_group':category,'media':len(embedded),'sha':record['sha256'],
                            'width':qp['width'],'height':qp['height'],'panels':['Human ego'],'episode':record['episode'],
                            'origin':' · '.join(filter(None,[source,k,chosen['version']])),'note':' '.join(filter(None,[reason,chosen.get('note','已有转换录像，供检查手型与接触。')]))})
            embedded.append(out)
    assert len(catalog)==len({v['key'] for v in catalog})
    real=publication['real']
    (DEST/'发布任务核对.json').write_text(json.dumps(dict(revision=publication['revision'],sim=records,real=real),ensure_ascii=False,indent=2))
    display_page(catalog,records,embedded)
    print(len(records),dict(Counter(r['status'] for r in records)),len(real),flush=True)


if __name__=='__main__':
    build()
