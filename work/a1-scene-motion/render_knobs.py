"""Render both existing camera inputs without changing the task, Worker or stage."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

root=Path(__file__).resolve().parent
run=root.parent
items=json.loads((root/'inputs.json').read_text())
paths=[]
for k,views in items.items():
    ego=next(iter(views.values()))
    if not (k.startswith('rotate_') and 'registered_scene/' in ego['stage']):continue
    for view,m in views.items():
        dest=root/k/view;dest.mkdir(parents=True,exist_ok=True)
        (dest/'input.json').write_text(json.dumps(m))
        camera=run/'a1-camera-release/published'/k/view/'extrinsics.npz'
        shutil.copyfile(camera,dest/camera.name)
        assert hashlib.sha256(Path(m['worker']).read_bytes()).hexdigest()==m['worker_sha256']
        paths.append(dest)
renderer=run/'a1-camera-release/render.py'
subprocess.run(['bash',str(run/'run_env41.sh'),str(run/'a1-overnight/render_jacket.py'),str(renderer),*map(str,paths)],check=True)
for p in paths:
    r=json.loads((p/'render.json').read_text())
    assert r['scene_motion']['verified_frames']==r['frames']
    assert r['max_pts_error_s']<.001 and r['max_camera_matrix_error']<1e-7
print('Both registered knobs and both views verified.')
