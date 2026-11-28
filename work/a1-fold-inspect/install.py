"""Check both complete video streams, then publish only the two garment demonstrations."""
import base64, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
art=Path.home()/'Documents/Codex/artifacts/a1-grasp-side';release=art/'release';work=Path(__file__).resolve().parents[1]
page=Path.home()/'Downloads/InternData-A1-A基础操作-机械臂与人手对照.html'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def contents(p):
    return {k.decode():hashlib.sha256(data).digest() for k,data in re.findall(rb'<script type="application/octet-stream" id="media-([^"]+)">([^<]*)</script>',p.read_bytes())}
def clock(path):
    result=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height:frame=best_effort_timestamp_time','-of','json',str(path)]))
    assert (result['streams'][0]['width'],result['streams'][0]['height'])==(1280,360)
    return [float(f['best_effort_timestamp_time']) for f in result['frames']]
def read(p):return json.loads(p.read_text())
old=contents(page);specs=dict(arg.split('=') for arg in sys.argv[1:])
assert set(specs)=={'fold_short_shirts','fold_short_pants'}
for k,v in specs.items():
    job=art/('fold-'+v);p=job/'review/tasks'/k;primary=release/'review/tasks'/k;dr=job/'final'/k;report=read(p/'render.json');prior=read(primary/'render.json');qa=read(dr/'verify.json');meta=read(p/'input.json')
    assert report['inputs'][1:]==prior['inputs'][1:] and report['inputs'][0]==sha(dr/'worker.npz')==qa['worker']==meta['worker_sha256'] and prior['inputs'][0]!=qa['worker']
    assert report['inputs'][1]==sha(p/'extrinsics.npz') and report['output_sha256']==sha(p/'pair.mp4') and report['ego_mesh']==meta['ego_mesh']=='left_sleeve' and meta['sleeve_start']==.25
    assert report['cloth_points_sha256']==qa['fold_visibility']['cloth_points_sha256'] and report['frames']==1200 and qa['fold_visibility']['visible_frames']==1200 and report['max_camera_matrix_error']==0 and report['max_pts_error_s']<.001 and not qa['reasons'] and qa['fold_visibility']['floating_arm_frames']==0 and qa['fold_visibility']['min_visible_finger_pixels']>=60
    assert len(clock(p/'pair.mp4'))==1200 and clock(p/'pair.mp4')==clock(primary/'pair.mp4')
    print(k,v,qa['fold_visibility'],flush=True)
subprocess.run([sys.executable,work/'a1-grasp-side/stage.py',*['fold-'+v+'/'+k for k,v in specs.items()]],check=True)
subprocess.run([sys.executable,work/'a1-recorded-camera/publish.py','--joint-review','--joint-staging','--html-only'],check=True)
staged=release/'机械臂与人手对照.html';new=contents(staged);assert new.keys()==old.keys() and {k for k in new if new[k]!=old[k]}==set(specs)
env=dict(os.environ,NODE_PATH=str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules'))
subprocess.run(['node',work/'a1-recorded-camera/check-viewer.cjs',staged],env=env,check=True)
tmp=page.with_suffix('.html.fold-new');shutil.copyfile(staged,tmp);os.replace(tmp,page);assert sha(page)==sha(staged)
fn=art/'latest.json';manifest=read(fn)
for k,v in specs.items():
    pre=f'fold-{v}';manifest['changes'][k]=dict(trajectory=f'{pre}/final/{k}/worker.npz',views={'tasks':f'{pre}/review/tasks/{k}/pair.mp4'},worker=read(art/pre/'final'/k/'verify.json')['worker'],audit=f'{pre}/final/{k}/verify.json')
tmp=fn.with_suffix('.fold-new');tmp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False));tmp.replace(fn)
subprocess.run([sys.executable,work/'a1-joint-replan/package.py'],check=True);print('Published',page,flush=True)
