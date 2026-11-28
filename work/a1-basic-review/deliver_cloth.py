"""Package only completed Isaac renders that agree with the released video timeline."""
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

base=Path(tempfile.gettempdir())/'a1-basic-review'
root='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-basic-review'
dataset=Path.home()/'Downloads/InternData-A1-按发布任务配对'
def remote(path):
    return subprocess.check_output(['ssh','ego-data','cat '+path])
def pts(path):
    result=subprocess.check_output(['ffprobe','-loglevel','error','-show_entries','frame=best_effort_timestamp_time','-select_streams','v:0','-of','json',path])
    return [f['best_effort_timestamp_time'] for f in json.loads(result)['frames']]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for t,name,idx in [('fold_short_pants','叠短裤',15),('fold_short_shirts','叠短袖衬衫',13),('fold_towels','叠毛巾',14)]:
    rd=root+'/'+t
    render=json.loads(remote(rd+'/render.json'))
    src=json.loads(remote(rd+'/retarget.json'))
    assert render['worker_sha256']==src['worker_sha256'] and render['mesh_max_abs']==0
    assert max(max(e) for e in src['reach_error_m'].values())<.005
    local=dataset/'基础操作-布料'/t
    prior_path=local/'核验.json'
    prior=json.loads(prior_path.read_text()) if prior_path.is_file() else {}
    old=prior.get('video',{})
    pair=base/(t+'.pair.mp4')
    local_ego=local/'Human-ego.mp4'
    if prior.get('render')==render and prior.get('source')==src and local_ego.exists() and sha(local_ego)==old.get('ego_sha256') and pair.exists() and sha(pair)==old.get('pair_sha256'):
        rows.append(dict(old,src=str(pair)))
        continue
    human=base/(t+'.ego.mp4')
    subprocess.run(['scp','-q','ego-data:'+rd+'/ego.mp4',str(human)],check=True)
    robot=base/(t+'.robot.mp4')
    if not (robot.exists() and prior.get('source',{}).get('robot')==src['robot'] and sha(robot)==old.get('robot_sha256')):
        subprocess.run(['scp','-q','ego-data:'+src['robot'],str(robot)],check=True)
    frames=pts(robot)
    assert len(frames)==src['frames'] and pts(human)==frames
    pair=base/(t+'.pair.mp4')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',robot,'-i',human,'-filter_complex','[0:v]scale=640:360,setsar=1[a];[1:v]scale=640:360,setsar=1[b];[a][b]hstack','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','20','-movflags','+faststart',pair],check=True)
    assert pts(pair)==frames
    item=dict(key=t,name=name,family=idx,episode=src['episode'],frames=len(frames),fps=round((len(frames)-1)/float(frames[-1])),trajectory_sha256=src['mesh_sha256'],robot_sha256=sha(robot),ego_sha256=sha(human),pair_sha256=sha(pair),src=str(pair))
    rows.append(item)
    local=dataset/'基础操作-布料'/t;local.mkdir(exist_ok=True,parents=True)
    import shutil
    shutil.copy2(human,local/'Human-ego.mp4')
    (local/'核验.json').write_text(json.dumps(dict(source=src,render=render,timestamps_equal=True,video={k:v for k,v in item.items() if k!='src'}),ensure_ascii=False,indent=2))
    print(t,len(frames),flush=True)
manifest=base/'additional.json'
prior=json.loads(manifest.read_text()) if manifest.exists() else []
manifest.write_text(json.dumps([r for r in prior if r['key'] not in {s['key'] for s in rows}]+rows,ensure_ascii=False))
