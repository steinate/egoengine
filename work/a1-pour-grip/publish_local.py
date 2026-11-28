"""Release just the selected vessel clips into the existing offline library."""
from pathlib import Path
import base64,hashlib,json,os,re,shutil,subprocess,sys
root=Path(__file__).resolve().parents[1];art=Path.home()/'Documents/Codex/artifacts/a1-grasp-side';home=Path.home()/'Downloads';name='InternData-A1-A基础操作-机械臂与人手对照.html';live=home/name
def content(path):
    pattern=re.compile(rb'<script type="application/octet-stream" id="media-([^"]+)">([^<]*)</script>')
    return {m[1].decode():hashlib.sha256(m[2]).digest() for m in pattern.finditer(path.read_bytes())}
def subprocess_run(*args,env=None):
    subprocess.run(args,check=True,env=env)
old=content(live);spec=dict(a.split(':') for a in sys.argv[1:]);assert len(spec)==4
for k,v in spec.items():
    src=art/('pour-'+v)
    for view in ['tasks','detail']:
        p=src/'review'/view/k;receipt=json.loads((p/'render.json').read_text());assert receipt['output_sha256']==hashlib.sha256((p/'pair.mp4').read_bytes()).hexdigest()
subprocess_run(sys.executable,str(root/'a1-grasp-side/stage.py'),*['pour-'+v+'/'+k for k,v in spec.items()])
subprocess_run(sys.executable,str(root/'a1-recorded-camera/publish.py'),'--joint-review','--joint-staging','--html-only')
staged=art/'release/机械臂与人手对照.html';new=content(staged);assert {k for k in old if old[k]!=new[k]}==set(spec) and set(new)-set(old)=={k+'-detail' for k in spec}
env=dict(os.environ,NODE_PATH=str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules'))
subprocess_run('node',str(root/'a1-recorded-camera/check-viewer.cjs'),str(staged),env=env)
tmp=live.with_suffix('.html.new');shutil.copyfile(staged,tmp);os.replace(tmp,live);assert hashlib.sha256(live.read_bytes()).digest()==hashlib.sha256(staged.read_bytes()).digest()
manifest=art/'latest.json';rows=json.loads(manifest.read_text());folder=home/'InternData-A1-倒水与倒白酒';folder.mkdir(exist_ok=True)
for k,v in spec.items():
    pr='pour-'+v;src=art/pr/'final'/k;motion=json.loads((src/'verify.json').read_text()); clipname=('倒水' if 'water' in k else '倒白酒')+'-'+('左手' if 'left' in k else '右手')+'.mp4';shutil.copy2(art/pr/'review/tasks'/k/'pair.mp4',folder/clipname)
    rows['changes'][k]=dict(trajectory=f'{pr}/final/{k}/worker.npz',views={view:f'{pr}/review/{view}/{k}/pair.mp4' for view in ['tasks','detail']},worker=motion['worker'],audit=f'{pr}/final/{k}/verify.json')
tmp=manifest.with_suffix('.new');tmp.write_text(json.dumps(rows,ensure_ascii=False,indent=2));tmp.replace(manifest)
subprocess_run(sys.executable,str(root/'a1-joint-replan/package.py'))
print('Updated',len(spec),'primary streams; all',len(old)-len(spec),'unaffected streams retained byte-for-byte in identical base64 encoding.')
