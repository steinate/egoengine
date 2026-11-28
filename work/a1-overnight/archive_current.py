"""Preserve each reviewable pose independently, including unreleased episodes that still need repair."""
from publish import *
def main():
    installed=load(accepted) if accepted.is_file() else {}
    dst=D/'InternData-A1-逐任务IK';dst.mkdir(exist_ok=True)
    for k,meta in plan.items():
        if meta['freeze'] or k in installed:continue
        ver=meta['variant'];digest=meta['worker'];target=dst/(k+'.zip')
        if target.exists():
            with zipfile.ZipFile(target) as z:
                if json.loads(z.read('config.json'))['worker_sha256']==digest:continue
        d=folder(k,ver);q=details(k,ver)
        if ver=='registered_drawer':
            verified=D/'InternData-A1-中层抽屉-左手-复现.zip'
            with zipfile.ZipFile(verified) as z:assert hashlib.sha256(z.read('worker.npz')).hexdigest()==digest
            shutil.copyfile(verified,target);continue
        if (d/'video.json').exists() and sha(d/'worker.npz')==digest:
            bundle(k,d,q);continue
        p=A/'a1-all-grasps/poses/published'/k
        cams=A/'a1-all-grasps/cameras'/k
        assert sha(p/'worker.npz')==digest
        cfg=load(p/'config.json')
        with tempfile.TemporaryDirectory(dir=B) as scratch:
            tmp=Path(scratch);files=[(p/'worker.npz','worker.npz'),(HERE/'replay.py','replay.py')]
            cfg.update(worker_sha256=digest,interaction_windows=[e['window'] for e in meta['events']],review=q,recorded_video_sha256=meta['triplet'])
            for view in (meta['view'],'front'):
                cal=cams/view/'extrinsics.npz';m=load(cams/view/'input.json');sources=meta['events'];source=cfg['episode']['input']
                m.update(worker=str(cfg['source_worker']),worker_sha256=digest)
                # Hashes taken from the corresponding verified camera inputs.
                row=next(x for x in load(A/'a1-three-view-review/entries.json') if x['key']==k)
                spec=row['config']['views'][view];r=dict(inputs=[digest,sha(cal),spec['stage_sha256'],spec['robot_sha256']])
                assert sha(cal)==spec['camera_sha256']
                f=tmp/(view+'-input.json');f.write_text(json.dumps(m))
                g=tmp/(view+'-render.json');g.write_text(json.dumps(r))
                files += [(f,view+'/input.json'),(g,view+'/render.json'),(cal,view+'/extrinsics.npz')]
            f=tmp/'config.json';f.write_text(json.dumps(cfg,ensure_ascii=False));files.append((f,'config.json'));pub.compress(target,files)
    print('archived',sum((dst/(k+'.zip')).is_file() for k,r in plan.items() if not r['freeze']))
if __name__=='__main__':main()
