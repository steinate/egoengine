"""Render the archived Worker pose against its original episode in an installed Isaac 4.1 workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path,help='Extracted configuration archive')
    parser.add_argument('task',help='Key in inventory.json')
    parser.add_argument('--run',type=Path,required=True,help='Installed egoengine-workspace/run directory')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check',action='store_true',help='Check assets, pose, and cameras without starting Isaac')
    args=parser.parse_args()
    base=args.archive.resolve();inventory=json.loads((base/'inventory.json').read_text())
    task=inventory[args.task];motion=base/'poses/published'/args.task/'worker.npz'
    digest=json.loads((base/'poses/published'/args.task/'config.json').read_text())['motion_sha256']
    if sha(motion)!=digest:raise ValueError('Saved pose checksum mismatch')
    registration=base/'registered_drawer'
    if args.task=='push_the_storagefurniture_left_arm_middle' and (registration/'config.json').is_file():
        import sys
        assert json.loads((registration/'config.json').read_text())['worker_sha256']==digest
        subprocess.run([sys.executable,str(registration/'replay.py'),'--run',str(args.run.resolve()),'--output',str(args.output.resolve()/args.task)]+(['--check'] if args.check else []),check=True)
        return
    cams=base/'cameras'/args.task;hashes=json.loads((cams/'verified.json').read_text());views=[]
    for view in (task['view'],'front'):
        path=cams/view;meta=json.loads((path/'input.json').read_text())
        if sha(path/'extrinsics.npz')!=hashes[view+'/extrinsics.npz'] or sha(path/'input.json')!=hashes[view+'/input.json']:
            raise ValueError('Calibration checksum mismatch')
        for key in ('stage','robot'):
            if not Path(meta[key]).is_file():raise FileNotFoundError(meta[key])
        if args.check:continue
        location=args.output.resolve()/args.task/view;location.mkdir(parents=True,exist_ok=True)
        receipt_input=base/'released'/args.task/view/'input.json'
        if receipt_input.is_file():meta=json.loads(receipt_input.read_text())
        meta.update(worker=str(motion),worker_sha256=digest)
        (location/'input.json').write_text(json.dumps(meta,ensure_ascii=False))
        shutil.copy2(path/'extrinsics.npz',location/'extrinsics.npz');views.append(location)
    if views:
        for view in views:
            subprocess.run(['bash',args.run/'run_env41.sh',args.run/'a1-camera-release/render.py',view],check=True)
            receipt=json.loads((view/'render.json').read_text())
            if receipt['inputs'][0]!=digest or receipt['frames']!=task['frames'] or sha(view/'pair.mp4')!=receipt['output_sha256']:
                raise ValueError('Rendered clip differs from its receipt')
    print(args.task, digest)
if __name__=='__main__':main()
