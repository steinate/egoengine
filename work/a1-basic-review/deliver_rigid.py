"""Verify the newest, textured rigid-body replays and add them to the offline viewer."""
import subprocess
import json
import tempfile
import hashlib
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

base=Path(tempfile.gettempdir())/'a1-basic-review'
server='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-basic-review'
local=Path.home()/'Downloads/InternData-A1-按发布任务配对/基础操作-GenManip'
spec={'watering_plants_right_arm':(31,'浇花 · 右手'),'organize_the_brushes':(1,'整理三把刷子'),'organize_the_alarm_clocks':(2,'整理闹钟'),'organize_colorful_cups':(3,'整理彩色杯'),'collect_the_shoes':(5,'收集鞋子'),'sort_the_table_waste':(7,'整理桌面废物'),'pick_the_priced_item':(24,'按价格选择商品'),'select_a_drink':(25,'选取饮料'),'organize_the_glues_language':(4,'整理三支胶水'),'organize_the_teaboxes_language':(6,'整理三个茶盒')}
def times(path):
    out=subprocess.check_output(['ffprobe','-loglevel','error','-show_entries','frame=best_effort_timestamp_time','-select_streams','v:0','-of','json',path])
    return [f['best_effort_timestamp_time'] for f in json.loads(out)['frames']]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def deliver(t):
    src=server+'/'+t
    out=local/t;out.mkdir(exist_ok=True,parents=True)
    def read(name):return json.loads(subprocess.check_output(['ssh','ego-data','cat '+src+'/'+name]))
    r=read('retarget.json');a=read('render.json');looks=read('looks.json')
    assert a['restored_looks'] and a['worker_sha256']==r['worker_sha256'] and a['world_matrix_error_bound']<=1e-7 and a['fixed_eye']
    assert max(e[-1] for e in r['reach_error_m'].values())<.035,(t,r['reach_error_m'])
    robot=base/(t+'.robot.mp4');ego=out/'Human-ego.mp4'
    prior_path=out/'核验.json'
    prior=json.loads(prior_path.read_text()) if prior_path.is_file() else {}
    old=prior.get('video',{})
    if not (robot.exists() and prior.get('source',{}).get('robot')==r['robot'] and sha(robot)==old.get('robot_sha256')):
        subprocess.run(['scp','-q','ego-data:'+r['robot'],str(robot)],check=True)
    if prior.get('render')==a and prior.get('source')==r and ego.exists() and sha(ego)==old.get('ego_sha256'):
        cached=Path(old['src'])
        if cached.is_file() and sha(cached)==old.get('pair_sha256'):
            return old
    subprocess.run(['scp','-q','ego-data:'+src+'/ego.mp4',str(ego)],check=True)
    pts=times(robot);assert len(pts)==r['frames'] and times(ego)==pts
    pair=base/(t+'.pair.mp4')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',robot,'-i',ego,'-filter_complex','[0:v]scale=640:360,setsar=1[a];[1:v]scale=640:360,setsar=1[b];[a][b]hstack','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','20',pair],check=True)
    assert times(pair)==pts
    family,name=spec[t]
    item=dict(key=t,family=family,name=name,episode=r['episode'],frames=len(pts),fps=round((len(pts)-1)/float(pts[-1])),src=str(pair),robot_sha256=sha(robot),ego_sha256=sha(ego),pair_sha256=sha(pair),trajectory_sha256=r['trajectory_sha256'])
    if r.get('production_robot') and not r.get('legacy_stage'):
        item['source_note']='机械臂来自配对生产记录头相机，按发布帧率编码'
    (out/'核验.json').write_text(json.dumps(dict(source=r,render=a,looks=looks,timestamps_equal=True,video=item),ensure_ascii=False,indent=2));print(t,len(pts),flush=True)
    return item
import sys
with ThreadPoolExecutor(3) as pool:items=list(pool.map(deliver,sys.argv[1:]))
p=base/'additional.json';old=json.loads(p.read_text())
p.write_text(json.dumps([r for r in old if r['key'] not in {i['key'] for i in items}]+items,ensure_ascii=False))
