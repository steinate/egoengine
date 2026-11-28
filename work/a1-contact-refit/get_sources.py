"""Collect registered baseline skeletons and calibration only, leaving scene assets in place."""
from pathlib import Path
import subprocess,tarfile,tempfile
from sync import local,remote,ssh
dest=local/'original';dest.mkdir(exist_ok=True)
if not (dest/'complete').exists():
    script="""import tarfile,sys,json,pathlib
r=pathlib.Path(%r)
rows=json.load(open(r/'a1-grasp-audit-1126/batch.json'))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as z:
 for row in rows:
  k=row['key'];c=row['config'];v=row['recorded_view']
  z.add(c['views'][v]['input']['worker'],arcname=k+'/worker.npz')
  for view in [v,'front']:z.add(r/'a1-camera-release/published'/k/view/'extrinsics.npz',arcname=k+'/'+view+'/extrinsics.npz')
"""%remote
    with tempfile.TemporaryFile() as f:
        subprocess.run(ssh+['python3 -'],input=script.encode(),stdout=f,check=True);f.seek(0)
        with tarfile.open(fileobj=f,mode='r:gz') as z:z.extractall(dest)
    (dest/'complete').touch()
