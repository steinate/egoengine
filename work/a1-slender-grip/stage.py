from pathlib import Path
import shutil,json,hashlib,sys
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for d in (root/'final').iterdir():
    if not d.is_dir() or d.name.startswith('.'):continue
    cfg=json.loads((d/'config.json').read_text())
    assert sha(d/'worker.npz')==cfg['worker']
    pub=root.parent/'a1-camera-release/published'/d.name
    for view in ('tasks','front'):
        v=d/view;v.mkdir(exist_ok=True)
        m=json.loads((pub/view/'input.json').read_text())
        assert m['worker_sha256']==cfg['original_worker']
        if view=='tasks' and cfg.get('ego_mesh'):
            m.update(ego_mesh=cfg['ego_mesh'],sleeve_start=cfg['sleeve_start'])
        m.update(worker=str(d/'worker.npz'),worker_sha256=cfg['worker'])
        (v/'input.json').write_text(json.dumps(m))
        shutil.copyfile(pub/view/'extrinsics.npz',v/'extrinsics.npz')
