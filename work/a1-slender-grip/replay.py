"""Re-render a delivered Worker motion with the original InternData-A1 episode and camera."""
import argparse, hashlib, json, shutil, subprocess
from pathlib import Path

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('task');p.add_argument('--run',type=Path,required=True)
    p.add_argument('--view',choices=['tasks','front'],default='tasks')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prefix',action='append',nargs=2,metavar=('OLD','NEW'),default=[])
    args=p.parse_args();run=args.run.resolve();out=args.output.resolve()/args.task/args.view
    root=Path(__file__).resolve().parent;task=root/args.task
    cfg=json.loads((task/'config.json').read_text());v=cfg['views'][args.view]
    src=task/args.view;m=json.loads((src/'input.json').read_text())
    mappings=[(cfg['original_run'],str(run)),*args.prefix]
    for key in ('stage','robot','layout','original','parquet','raw','camera_source'):
        if not m.get(key):continue
        for before,after in mappings:
            if m[key]==before or m[key].startswith(before.rstrip('/')+'/'):
                m[key]=after.rstrip('/')+m[key][len(before.rstrip('/')):];break
    m['worker']=str(task/'worker.npz')
    for path,expected in [(task/'worker.npz',cfg['motion']['sha256']),(src/'extrinsics.npz',v['camera_sha256']),(Path(m['stage']),v['stage_sha256']),(Path(m['robot']),v['robot_sha256'])]:
        if digest(path)!=expected:raise ValueError('Source hash mismatch: '+str(path))
    for item in cfg['scene_inputs']:
        path=item['path']
        for before,after in mappings:
            if path.startswith(before.rstrip('/')+'/'):
                path=after.rstrip('/')+path[len(before.rstrip('/')):];break
        if digest(Path(path))!=item['sha256']:raise ValueError('Original scene track differs: '+path)
    if out==src:raise ValueError('Use a separate replay output directory')
    out.mkdir(exist_ok=True,parents=True);shutil.copy2(src/'extrinsics.npz',out/'extrinsics.npz')
    (out/'input.json').write_text(json.dumps(m))
    subprocess.run(['bash',str(run/'run_env41.sh'),str(run/'a1-camera-release/render.py'),str(out)],cwd=run,check=True)
    if (out/'error.log').exists():raise RuntimeError((out/'error.log').read_text())
    receipt=json.loads((out/'render.json').read_text())
    assert receipt['inputs']==[cfg['motion']['sha256'],v['camera_sha256'],v['stage_sha256'],v['robot_sha256']]
    assert receipt['frames']==cfg['source_frames'] and receipt['output_sha256']==digest(out/'pair.mp4')
    print(out/'pair.mp4')
if __name__=='__main__':main()
