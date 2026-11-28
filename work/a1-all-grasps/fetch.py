"""Fetch only checked media and small per-task review/IK artifacts."""
from pathlib import Path
from variants import FITTERS, PEN_VARIANTS
import subprocess,tarfile,tempfile,sys,json
dest=Path.home()/'Documents/Codex/artifacts/a1-all-grasps'
remote='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-all-grasps'
ssh=['ssh','-S','/tmp/a1-grasp-work-%C','aliyun']
existing={p.parent.name:json.loads(p.read_text()) for p in (dest/'released').glob('*/verified.json')}
code='''from pathlib import Path
import tarfile,sys,json
base=Path(%r);seen=%r
with tarfile.open(fileobj=sys.stdout.buffer,mode="w|gz") as t:
 for v in [*%r, *[p.name for p in base.glob('knob-*') if p.is_dir()]]:
  for f in (base/v).glob("*.json"):t.add(f,arcname=str(f.relative_to(base)))
 for f in (base/"gates").glob("*/*.json"):t.add(f,arcname=str(f.relative_to(base)))
 for ready in (base/"released").glob("*/verified.json"):
  p=ready.parent
  v=json.loads(ready.read_text())["variant"]
  if seen.get(p.name)==json.loads(ready.read_text()):continue
  for f in list(p.rglob("*"))+[base/("candidate" if v=="after" else v)/p.name/"worker.npz"]:
   if f.is_file() and f.name in ("verified.json","worker.npz","config.json","extrinsics.npz","render.json","pair.mp4","input.json"):
    t.add(f,arcname=str(f.relative_to(base)) if f.name!="worker.npz" else str((p/f.name).relative_to(base)))
'''%(remote,existing,FITTERS+PEN_VARIANTS+('anchor','outward_push','parcel_glide','slice_shoulder'))
with tempfile.TemporaryFile() as fp:
 subprocess.run(ssh+['python3 -'],input=code.encode(),stdout=fp,check=True);fp.seek(0)
 with tarfile.open(fileobj=fp) as t:t.extractall(dest)
print('received',len(list((dest/'released').glob('*/verified.json'))),flush=True)
