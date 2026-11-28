from pathlib import Path
import json,sys,subprocess,tarfile,tempfile,shutil,hashlib
work=Path(__file__).resolve().parents[1];sys.path.insert(0,str(work/'a1-all-grasps'))
from compose import make
art=Path.home()/'Documents/Codex/artifacts/a1-handle-wrap'
def fetch(k,v,probes=False):
    base='/mnt/data/pengjiaqi/egoengine-workspace/run'
    names=[f'a1-handle-wrap/{k}/probe.npz'] if probes else [f'a1-all-grasps/{v}/{k}/worker.npz',f'a1-all-grasps/{v}/{k}/surface_load.npz']+[f'a1-all-grasps/released/{k}/'+n for n in ['config.json','verified.json']+[f'{view}/{n}' for view in ['tasks','front'] for n in ['extrinsics.npz','render.json','input.json','pair.mp4']]]
    dest=art/k;dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=art) as tmp,tempfile.TemporaryFile() as fp:
        subprocess.run(['ssh','-S','/tmp/a1-grasp-work-%C','aliyun',f'cd {base} && tar cf - '+' '.join(names)],stdout=fp,check=True);fp.seek(0)
        with tarfile.open(fileobj=fp) as t:
            assert set(t.getnames())==set(names);t.extractall(tmp)
        p=Path(tmp)
        if probes:shutil.copy2(p/names[0],dest/'probe.npz');return
        dr=p/'a1-all-grasps/released'/k;cfg=json.loads((dr/'config.json').read_text());assert json.loads((dr/'verified.json').read_text())['variant']==v
        assert hashlib.sha256((p/names[0]).read_bytes()).hexdigest()==cfg['worker_sha256'];shutil.copy2(p/names[0],dr/'worker.npz');shutil.copy2(p/names[1],dr/'surface_load.npz');make(dr/'verified.json');shutil.copytree(dr,dest,dirs_exist_ok=True)
if __name__=='__main__':
    for k in sys.argv[2:]:
        if k.startswith('pour_water'):fetch(k,sys.argv[1],'--probe' in sys.argv)
