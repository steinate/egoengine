"""Verify every archived view against the deployed assets and expose the frozen per-task registries."""
from pathlib import Path
import hashlib,json,os,shutil,sys
root=Path(__file__).resolve().parent;run=root.parent;bundle=root/'published';seen={}
def check(f,expected):
    f=Path(f)
    if f not in seen:
        h=hashlib.sha256()
        with f.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
        seen[f]=h.hexdigest()
    if seen[f]!=expected:raise ValueError(str(f))
def link(f,dest):
    if dest.is_symlink() and dest.resolve()==f.resolve():return
    if dest.exists():raise FileExistsError(dest)
    dest.symlink_to(f)
views=0
for f in sorted(bundle.glob('*/config.json')):
    c=json.loads(f.read_text());k=c['key'];src=run/c['matched_motion_path']/'worker.npz';check(src,c['motion']['sha256']);link(src,f.parent/'worker.npz')
    pr=root/'provenance'/k/'ik-parameters.npz';check(pr,c['fitted_parameters']['sha256']);link(pr,f.parent/pr.name)
    for item in c['scene_inputs']:check(item['path'],item['sha256'])
    for v,view in c['views'].items():
        check(view['input']['stage'],view['stage_sha256']);check(view['input']['robot'],view['robot_sha256']);check(f.parent/'views'/v/'extrinsics.npz',view['camera_sha256']);views+=1
    latest=root/'production/final'/k
    if (latest/'recipe.json').exists():
        for name in ['recipe.json','solver-input']:link(latest/name,f.parent/name)
print('Verified',len(list(bundle.glob('*/config.json'))),'per-task configurations and',views,'view inputs.')
