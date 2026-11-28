"""Replay a saved Worker solution on its original registered scene using Isaac Sim 4.1."""
import argparse, hashlib, json, shutil, subprocess, tempfile
from pathlib import Path
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def verify(path, expected):
    if digest(path)!=expected:raise ValueError(f'Wrong input digest: {path}')
def run():
    arg=argparse.ArgumentParser();arg.add_argument('task');arg.add_argument('--view');arg.add_argument('--run',type=Path,required=True,help='Deployed egoengine-workspace/run directory');arg.add_argument('--out',type=Path,required=True);arg.add_argument('--check-only',action='store_true');a=arg.parse_args();bundle=Path(__file__).resolve().parent;path=bundle/a.task;cfg=json.loads((path/'config.json').read_text());v=a.view or cfg['default_view'];view=cfg['views'][v];m=dict(view['input']);workspace=a.run.resolve();source_root=cfg['original_run']
    for field in ('layout','original','stage','parquet','camera_source','raw','robot'):
        value=m.get(field)
        if isinstance(value,str) and value.startswith(source_root+'/'):m[field]=str(workspace/value[len(source_root)+1:])
    pose=path/'worker.npz';cam=path/'views'/v/'extrinsics.npz';verify(pose,cfg['motion']['sha256']);verify(cam,view['camera_sha256']);verify(Path(m['robot']),view['robot_sha256']);verify(Path(m['stage']),view['stage_sha256'])
    for item in cfg.get('scene_inputs',[]):
        p=item['path'];p=workspace/p[len(source_root)+1:] if p.startswith(source_root+'/') else Path(p);verify(p,item['sha256'])
    if v=='front':
        m['source_run']=source_root
        for rel,expected in cfg['front_character_inputs'].items():
            verify(workspace/rel,expected)
        for name,expected in view['renderer_sha256'].items():
            verify(bundle/'code'/('a1-idle-review' if m.get('idle_release_renderer') else 'a1-front-review')/name,expected)
    if a.check_only:print(cfg['key'],v,'input hashes verified');return
    dest=a.out.resolve();dest.mkdir(exist_ok=True,parents=True);m.update(worker=str(pose),worker_sha256=cfg['motion']['sha256'])
    with tempfile.TemporaryDirectory(dir=workspace,prefix='.worker-replay-') as scratch:
        code=Path(scratch)
        guarded = 'worker_guard' in m
        renderer = 'a1-sort-posture' if guarded else 'a1-fold-release'
        scripts = ('render.py', 'worker_skin.py', 'guard.py') if guarded else ('render.py', 'worker_skin.py')
        if v == 'front':
            renderer = 'a1-front-review'
            scripts = ('render.py','worker_skin.py','guard.py','front_skin.py')
        if m.get('idle_release_renderer'):
            renderer='a1-idle-review'
            scripts=('render.py','worker_skin.py','guard.py','front_skin.py')
        if m.get('ego_full_garment'):
            renderer='a1-idle-review'
            scripts=('render.py','worker_skin.py','guard.py','front_skin.py')
        for script in scripts:
            family='a1-body-contact-view' if m.get('ego_full_garment') and script=='worker_skin.py' else renderer
            source=bundle/'code'/family/script
            if m.get('ego_full_garment'):verify(source,view['renderer_sha256'][script])
            shutil.copy2(source,code/script)
        with tempfile.TemporaryDirectory(dir=dest,prefix='.render-') as job:
            job=Path(job);(job/'input.json').write_text(json.dumps(m));shutil.copy2(cam,job/'extrinsics.npz')
            subprocess.run(['bash',str(workspace/'run_env41.sh'),str(code/'render.py'),str(job)],cwd=workspace,check=True)
            receipt=json.loads((job/'render.json').read_text())
            assert receipt['inputs']==[cfg['motion']['sha256'],view['camera_sha256'],view['stage_sha256'],view['robot_sha256']] and receipt['frames']==m['frames'] and receipt['max_pts_error_s']<.001
            verify(job/'pair.mp4',receipt['output_sha256'])
            outputs = ['pair.mp4', 'render.json', 'input.json', 'extrinsics.npz']
            if guarded:
                assert receipt['guard_settings'] == m['worker_guard']
                outputs.append('surface-by-frame.npz')
            for f in outputs:
                (job/f).replace(dest/f)
if __name__=='__main__':run()
