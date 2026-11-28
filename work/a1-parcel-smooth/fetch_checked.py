"""Fetch one verified release without replacing other task data."""
from pathlib import Path
import tempfile,tarfile,subprocess,sys,json,shutil,hashlib
sys.path.insert(0,str(Path(__file__).parents[1]/'a1-all-grasps'))
from compose import make,base
k='pick_the_package_on_conveyor';v='parcel_glide';remote='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-all-grasps'
items=[f'{v}/{k}.json',f'gates/{v}/{k}.json',f'{v}/{k}/worker.npz',f'released/{k}/config.json',f'released/{k}/verified.json']
for cam in ['tasks','front']:
    items.extend(f'released/{k}/{cam}/{n}' for n in ['input.json','render.json','extrinsics.npz','pair.mp4'])
with tempfile.TemporaryDirectory(dir=base) as tmp:
    d=Path(tmp)
    with tempfile.TemporaryFile() as fp:
        subprocess.run(['ssh','-S','/tmp/a1-grasp-work-%C','aliyun',f'cd {remote} && tar cf - '+ ' '.join(items)],stdout=fp,check=True);fp.seek(0)
        with tarfile.open(fileobj=fp) as tar:
            assert set(tar.getnames())==set(items);tar.extractall(d)
    r=d/'released'/k;motion=d/v/k/'worker.npz';cfg=json.loads((r/'config.json').read_text());assert json.loads((r/'verified.json').read_text())['variant']==v
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==cfg['worker_sha256']
    shutil.copy2(motion,r/'worker.npz');make(r/'verified.json')
    for q in d.rglob('*'):
        if q.is_file():
            p=base/q.relative_to(d);p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(q,p)
vis=base/'pad_visibility.json';data=json.loads(vis.read_text());data[k]=cfg['smoothness']['visible'];vis.write_text(json.dumps(data))
