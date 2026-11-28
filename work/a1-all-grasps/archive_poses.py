"""Keep the exact native pose used on the website and the best tested alternative."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile

def archive_poses(base, ledger):
    manifest = {}
    for key, row in ledger.items():
        for role, variant in [('published', row['published_variant']), ('candidate', row['best_geometry_variant'])]:
            state = row['variants'][variant]
            manifest[f'{role}/{key}'] = (variant, state['motion'])
    root = base / 'poses'
    root.mkdir(exist_ok=True)
    wanted = {name: value for name, value in manifest.items()
              if not (root/name/'config.json').is_file() or not (root/name/'worker.npz').is_file()
              or hashlib.sha256((root/name/'worker.npz').read_bytes()).hexdigest() != value[1]}
    remote = '/mnt/data/pengjiaqi/egoengine-workspace/run/a1-all-grasps'
    script = '''
from pathlib import Path
import io, tarfile, json, sys, hashlib
root=Path(%r)
specs=json.loads((root/'inventory.json').read_text())
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tar:
 for name,(v,digest) in %r.items():
    role,k=name.split('/')
    spec=specs[k]
    motion=Path(spec['input']['worker']) if v=='before' else root/('candidate' if v=='after' else v)/k/'worker.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==digest,(k,v)
    f=motion.with_name('config.json')
    config=dict(task=k,variant=v,role=role,motion_sha256=digest,episode=spec,source_worker=str(motion))
    if f.is_file():config['ik_config']=json.loads(f.read_text())
    body=json.dumps(config,ensure_ascii=False).encode()
    entry=tarfile.TarInfo(name+'/config.json');entry.size=len(body);tar.addfile(entry,io.BytesIO(body))
    tar.add(motion,arcname=name+'/worker.npz')
''' % (remote,wanted)
    if wanted:
        with tempfile.TemporaryFile() as tmp:
            subprocess.run(['ssh','-S','/tmp/a1-grasp-work-%C','aliyun','python3 -'],input=script.encode(),stdout=tmp,check=True)
            tmp.seek(0)
            with tarfile.open(fileobj=tmp) as t:t.extractall(root)
    for name, (_, digest) in manifest.items():
        assert hashlib.sha256((root/name/'worker.npz').read_bytes()).hexdigest()==digest
    return manifest

def archive_cameras(base,ledger):
    camera_root=base/'cameras'
    cameras={k for k in ledger if not (camera_root/k/'verified.json').is_file()}
    if not cameras:return
    script="""
from pathlib import Path
import sys, json, hashlib, tarfile, io
root=Path('/mnt/data/pengjiaqi/egoengine-workspace/run/a1-all-grasps')
specs=json.loads((root/'inventory.json').read_text())
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tar:
 for k in %r:
    hashes={}
    for view in (specs[k]['view'],'front'):
        d=root.parent/'a1-camera-release/published'/k/view
        for name in ('input.json','extrinsics.npz'):
            tar.add(d/name,arcname=k+'/'+view+'/'+name)
            hashes[view+'/'+name]=hashlib.sha256((d/name).read_bytes()).hexdigest()
    content=json.dumps(hashes).encode();i=tarfile.TarInfo(k+'/verified.json');i.size=len(content);tar.addfile(i,io.BytesIO(content))
""" % sorted(cameras)
    camera_root.mkdir(exist_ok=True)
    with tempfile.TemporaryFile() as tmp:
        subprocess.run(['ssh','-S','/tmp/a1-grasp-work-%C','aliyun','python3 -'],input=script.encode(),stdout=tmp,check=True)
        tmp.seek(0)
        with tarfile.open(fileobj=tmp) as t:t.extractall(camera_root)
