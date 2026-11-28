from pathlib import Path
import json,shutil,hashlib,sys
run=Path.cwd();root=run/'a1-body-contact';reg=run/'a1-slim/published'
def read(path):return json.loads(path.read_text())
def stage(candidate):
    k=candidate.name;qa=read(candidate/'check.json');assert qa['ok']
    final=root/'final'/k
    if final.exists():return
    final.parent.mkdir(parents=True,exist_ok=True)
    tmp=final.with_name('.'+k);shutil.copytree(candidate,tmp)
    cfg=read(reg/k/'config.json');shutil.copyfile(reg/k/'worker.npz',tmp/'input-worker.npz')
    shutil.copyfile(reg/k/'config.json',tmp/'source-config.json');tmp.rename(final)
    for view,row in cfg['views'].items():
        dest=root/'review'/view/k;dest.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(reg/k/'views'/view/'extrinsics.npz',dest/'extrinsics.npz')
        meta=dict(row['input'],worker=str(final/'worker.npz'),worker_sha256=qa['worker'])
        p=dest/'input.json';p.with_suffix('.tmp').write_text(json.dumps(meta));p.with_suffix('.tmp').replace(p)
    print('STAGED',k,flush=True)
if __name__=='__main__':
    import fcntl
    lock=(root/'.stage.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    for p in root.glob('candidates/*/*/check.json'):
        if read(p)['ok']:stage(p.parent)
