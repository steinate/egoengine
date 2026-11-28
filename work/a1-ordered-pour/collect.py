"""Bind paired pixels, camera matrices and the stored joint solution to one receipt."""
from pathlib import Path
import json,subprocess,tarfile,sys,tempfile,hashlib,shutil,os
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'a1-all-grasps'))
from compose import make
ART=Path(os.getenv('POUR_ARTIFACT_ROOT', Path.home()/'Documents/Codex/artifacts/a1-ordered-pour'))
def collect(k,v,physics=False):
    remote='/mnt/data/pengjiaqi/egoengine-workspace/run';src=f'a1-all-grasps/{v}/{k}';rel=f'a1-all-grasps/released/{k}';a=ART/k;a.mkdir(parents=True,exist_ok=True)
    names=[src+'/probe.npz',src+'/sites.npz'] if physics else [src+'/worker.npz',src+'/contact.npz',rel+'/verified.json',rel+'/config.json']+[rel+'/'+view+'/'+name for view in ('tasks','front') for name in ('input.json','render.json','extrinsics.npz','pair.mp4')]
    with tempfile.TemporaryDirectory(dir=ART) as tmp,tempfile.TemporaryFile() as fp:
        cmd=['ssh','-o','ProxyJump=none','-o','ProxyCommand=none','-S',os.getenv('POUR_SSH_SOCKET','/tmp/a1-pour-direct-%C'),'aliyun','cd '+remote+' && tar cf - '+' '.join(names)]
        subprocess.run(cmd,stdout=fp,check=True);fp.seek(0)
        with tarfile.open(fileobj=fp) as t:
            assert set(t.getnames())==set(names);t.extractall(tmp)
        if physics:
            for n in ('probe.npz','sites.npz'):shutil.copy2(Path(tmp)/src/n,a/n)
            return
        cfg=json.loads((Path(tmp)/rel/'config.json').read_text());assert cfg['published_variant']==v
        sha=hashlib.sha256((Path(tmp)/src/'worker.npz').read_bytes()).hexdigest();assert cfg['worker_sha256']==sha
        for n in ['worker.npz','contact.npz']:shutil.copy2(Path(tmp)/src/n,Path(tmp)/rel/n)
        make(Path(tmp)/rel/'verified.json');shutil.copytree(Path(tmp)/rel,a,dirs_exist_ok=True)
if __name__=='__main__':
    for p in sys.argv[1:]:
        if ':' in p:collect(*p.split(':'),'--physics' in sys.argv)
