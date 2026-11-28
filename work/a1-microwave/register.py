"""Install the verified task in the server's active Worker replay registry."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess

run=Path.cwd()
key='open_the_microwave_from_scratch'
current=run/'a1-microwave'
target=current/'final'/key
registry=run/'a1-slim/published'
entry=registry/key
cfg=json.loads((target/'config.json').read_text())

def install(src,dst):
    tmp=dst.with_name(dst.name+'.microwave-tmp')
    tmp.unlink(missing_ok=True)
    shutil.copyfile(src,tmp)
    os.replace(tmp,dst)

def link(src,dst):
    tmp=dst.with_name(dst.name+'.microwave-tmp')
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(src)
    os.replace(tmp,dst)

assert hashlib.sha256((target/'worker.npz').read_bytes()).hexdigest()==cfg['motion']['sha256']
assert hashlib.sha256((target/'ik-parameters.npz').read_bytes()).hexdigest()==cfg['fitted_parameters']['sha256']
for v,x in cfg['views'].items():
    assert hashlib.sha256((entry/'views'/v/'extrinsics.npz').read_bytes()).hexdigest()==x['camera_sha256']
for name in ['render.py','worker_skin.py']:
    install(current/name,registry/'code/a1-fold-release'/name)
for name in ['worker.npz','ik-parameters.npz']:
    link(target/name,entry/name)
if not (registry/'code/a1-microwave').exists():
    (registry/'code/a1-microwave').symlink_to(current)
install(target/'config.json',entry/'config.json')
for v in cfg['views']:
    subprocess.run(['python3',str(registry/'replay.py'),key,'--run',str(run),'--view',v,'--out',str(current/'replay-proof'),'--check-only'],check=True)
