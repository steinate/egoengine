"""Render the staged, immutable Worker solutions in the registered source camera and fixed front view."""
from pathlib import Path
import json,hashlib,sys,subprocess,os
project=Path(__file__).resolve().parent
here=Path(os.environ.get('A1_SERIES',str(project)))
renderer=Path(os.environ.get('A1_RENDERER',str(project.parent/'a1-camera-release/render.py')))
def right_surface(k,rec):
    if renderer.name!='fluid_renderer.py':return True
    return read(Path(os.environ.get('A1_BAKED_SURFACE',project/k/'liquid'))/'surface.json')['geometry_sha256']==rec.get('fluid_surface_sha256')
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows={r['key']:r for r in read(here/'index.json')}
keys=[k for k in sys.argv[1:]] or list(rows)
for first in range(0,len(keys),6):
    batch=keys[first:first+6];jobs=[]
    for k in batch:
        p=here/k;c=read(p/'analysis.json');r=rows[k];sha=digest(p/'worker.npz');assert sha==c['worker_sha256']
        for view in [r['recorded_view'],'front']:
            dr=p/view;src=read(dr/'source.json')
            if digest(dr/'extrinsics.npz')!=r['inputs'][view][1]:raise ValueError(f'{k}/{view}: calibration differs from the archived episode')
            src.update(worker=str(p/'worker.npz'),worker_sha256=sha)
            # The deformed jacket overrides were baked for the old trajectory.
            src.pop('worker_guard',None);src.pop('front_surface',None)
            if k in ('fold_short_shirts','fold_short_pants') and not src.get('full_body'):src.setdefault('ego_mesh','left_sleeve')
            (dr/'input.json').write_text(json.dumps(src))
            if (dr/'render.json').exists() and (dr/'pair.mp4').exists():
                rec=read(dr/'render.json')
                if right_surface(k,rec) and rec['inputs']==[sha,*r['inputs'][view][1:]] and rec['output_sha256']==digest(dr/'pair.mp4'):continue
            jobs.append(str(dr))
    if jobs:subprocess.run(['bash',str(project.parent/'run_env41.sh'),str(renderer),*jobs],check=True)
    for k in batch:
        p=here/k;c=read(p/'analysis.json');r=rows[k];ok=True
        for v in [r['recorded_view'],'front']:
            try:
                dr=p/v;rec=read(dr/'render.json');assert right_surface(k,rec) and rec['inputs']==[c['worker_sha256'],*r['inputs'][v][1:]] and rec['frames']==r['frames'] and rec['max_pts_error_s']<.001 and rec['max_camera_matrix_error']<1e-6 and digest(dr/'pair.mp4')==rec['output_sha256']
            except Exception as exc:print('NEEDS RETRY',k,v,repr(exc),flush=True);ok=False
        if ok:print('DONE',k,flush=True)
