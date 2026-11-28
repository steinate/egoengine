"""Render the candidate on the exact camera and object-trajectory inputs of the published clip."""
import hashlib,json,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
run=root.parent
jobs=[]
for src in sorted(root.glob('rotate_*/config.json')):
    parent=src.parent; key=parent.name;cfg=json.loads(src.read_text());worker=parent/'worker.npz'
    assert hashlib.sha256(worker.read_bytes()).hexdigest()==cfg['worker_sha256']
    for view in ('tasks','front'):
        original=run/'a1-scene-motion-review'/key/view
        m=json.loads((original/'input.json').read_text());assert m['worker_sha256']==cfg['source_sha256']
        target=parent/view;target.mkdir(exist_ok=True);shutil.copy(original/'extrinsics.npz',target/'extrinsics.npz')
        m.update(worker=str(worker),worker_sha256=cfg['worker_sha256']);(target/'input.json').write_text(json.dumps(m))
        jobs.append(target)
subprocess.run(['bash',str(run/'run_env41.sh'),str(run/'a1-camera-release/render.py'),*map(str,jobs)],check=True)
for job in jobs:
    r=json.loads((job/'render.json').read_text())
    assert r['scene_motion']['verified_frames']==r['frames'] and r['max_camera_matrix_error']<1e-7 and r['max_pts_error_s']<.001
    assert hashlib.sha256((job/'pair.mp4').read_bytes()).hexdigest()==r['output_sha256']
