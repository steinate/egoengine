"""Fetch completed, checksum-addressed review inputs without copying simulator assets."""
import json,subprocess,tarfile,sys
from pathlib import Path
from tempfile import TemporaryFile
local=Path.home()/'Documents/Codex/artifacts/a1-contact-refit-review';local.mkdir(exist_ok=True)
remote='/mnt/data/pengjiaqi/egoengine-workspace/run'
ssh=['ssh','-o','BatchMode=yes','-p','837','root@123.57.187.96']
script="""from pathlib import Path
import sys,json
base=Path(%r)
files={}
for prefix in ('a1-contact-refit','a1-contact-refit-v2','a1-contact-refit-v3','a1-contact-refit-v4','a1-contact-refit-v5','a1-contact-refit-v6','a1-contact-refit-v7','a1-contact-refit-v8','a1-contact-refit-v9','a1-contact-refit-v10'):
 d=base/prefix
 for f in (d/'scores').glob('*.json'):
  files[str(f.relative_to(base))]=f.stat().st_size
  k=f.stem;dr=d/'smooth'/k
  for pattern in ['config.json','worker.npz','corrections.npz']:
   p=dr/pattern
   if p.exists():files[str(p.relative_to(base))]=p.stat().st_size
  if json.loads(f.read_text())['rejections']:continue
  for v in dr.glob('*/render.json'):
   for name in ['render.json','extrinsics.npz','input.json','pair.mp4']:
    p=v.with_name(name);files[str(p.relative_to(base))]=p.stat().st_size
  for sub,ext in [('arm','.npz'),('result','.npz'),('result','.json'),('onsets','.json'),('housing','.json'),('body','.json'),('tablemesh','.json')]:
   p=d/sub/(k+ext)
   if p.exists():files[str(p.relative_to(base))]=p.stat().st_size
print(json.dumps(files))
"""%remote
files=json.loads(subprocess.check_output(ssh+['python3 -'],input=script.encode()))
need=[k for k,v in files.items() if not (local/k).is_file() or (local/k).stat().st_size!=v]
if need:
 with TemporaryFile() as f:
    subprocess.run(ssh+[f'cd {remote} && tar -czf - -T -'],input=('\n'.join(need)+'\n').encode(),stdout=f,check=True)
    f.seek(0)
    with tarfile.open(fileobj=f,mode='r:gz') as tf:
        assert {p.name for p in tf}==set(need)
        tf.extractall(local)
print('Fetched',len(need),'files.',flush=True)
