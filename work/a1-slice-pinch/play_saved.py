"""Replay the archived native pose with its original robot recording, USD and two cameras."""
import argparse,hashlib,json,subprocess
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    par=argparse.ArgumentParser();par.add_argument('--run',type=Path,required=True,help='egoengine-workspace/run directory');par.add_argument('--output',type=Path,required=True);a=par.parse_args()
    here=Path(__file__).resolve().parent;motion=here/'worker.npz';cfg=json.loads((here/'config.json').read_text());assert sha(motion)==cfg['worker_sha256']
    args=[];old=Path('/mnt/data/pengjiaqi/egoengine-workspace/run')
    for view in ('tasks','front'):
        p=here/view;m=json.loads((p/'input.json').read_text());r=json.loads((p/'render.json').read_text());data=a.output.resolve()/view;data.mkdir(parents=True,exist_ok=True)
        for key,value in m.items():
            if isinstance(value,str) and value.startswith(str(old)+'/'):m[key]=str(a.run.resolve()/Path(value).relative_to(old))
        m.update(worker=str(motion),worker_sha256=sha(motion));cal=(p/'extrinsics.npz').read_bytes();(data/'extrinsics.npz').write_bytes(cal)
        assert [sha(motion),sha(data/'extrinsics.npz'),sha(Path(m['stage'])),sha(Path(m['robot']))]==r['inputs']
        (data/'input.json').write_text(json.dumps(m));args.append(data)
    subprocess.run(['bash',a.run/'run_env41.sh',a.run/'a1-camera-release/render.py',*args],check=True)
if __name__=='__main__':main()
