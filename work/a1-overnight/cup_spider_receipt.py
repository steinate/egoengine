"""Archive actual Worker poses, recorded camera receipts, and SPIDER controls; publish only audited renders."""
from sync import ART,HERE
from pathlib import Path
import json,hashlib,zipfile
def load(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save():
    task='organize_the_colorful_cups'
    source=ART/'media'/'overnight_cups_free_fingers'/task
    cfg=load(source/'config.json');sig=digest(source/'worker.npz')
    assert sig==cfg['worker_sha256']
    out=ART/'cup_coordination';out.mkdir(exist_ok=True)
    files={name:source/name for name in ['config.json','worker.npz','front/input.json','front/render.json','front/extrinsics.npz','tasks/input.json','tasks/render.json','tasks/extrinsics.npz']}
    files['solver/finger_coordination.py']=HERE/'finger_coordination.py';files['solver/cup_free_fingers.py']=HERE/'cup_free_fingers.py';files['solver/spider_worker_window.py']=HERE/'spider_worker_window.py'
    files['solver/SPIDER-LICENSE']=ART/'upstream/spider/LICENSE'
    runs={}
    for side in 'LR':
        base=ART/'spider_worker_strict'/task/side;r=load(base/'result.json')
        assert r['parent_sha256']==sig and r['official_module_sha256']==digest(ART/'upstream/spider/spider/optimizers/sampling.py')
        assert r['adapter_sha256']==digest(HERE/'spider_worker_window.py')
        assert len(r['evaluations'])==r['samples']*2*len(r['iterations']) and len(r['iterations'])==3
        for n in ['result.json','controls.npz']:files['trials/'+side+'/'+n]=base/n
        last=r['iterations'][-1]
        runs[side]=dict(official_commit=r['official_commit'],frames=r['frame_range'],evaluations=len(r['evaluations']),nominal=last['nominal'],low_friction=last['low_friction'])
    cams=load(ART/'camera_target'/(task+'.json'));files['camera-target.json']=ART/'camera_target'/(task+'.json')
    evidence=dict(task=task,motion=sig,status='candidate',official_ego=cams,camera_exception='用户允许出画帧采用固定正面、额外杯把近景和逐帧几何复验，保留官方 ego',finger_pose=[dict(side=e['side'],before=e['before'],after=e['after']) for e in cfg['events']],short_horizon_SPIDER=runs)
    evidence['files']={k:digest(v) for k,v in files.items()};receipt=out/'cup-ik-and-spider.json';receipt.write_text(json.dumps(evidence,indent=2,ensure_ascii=False));files['receipt.json']=receipt
    target=out/'organize_the_colorful_cups-candidate.zip';tmp=target.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as archive:
        for n,p in files.items():archive.write(p,n)
    with zipfile.ZipFile(tmp) as archive:assert archive.testzip() is None
    tmp.replace(target);print(target,flush=True)
if __name__=='__main__':save()
