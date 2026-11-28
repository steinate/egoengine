"""Register the exact published per-task IK and view settings alongside the server-side trajectories."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile,zipfile
def register(manifest):
    tasks=json.loads(manifest.read_text());release=manifest.parent/'cohorts'/manifest.stem
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp);bundle=release/'worker-release.zip'
        with zipfile.ZipFile(bundle) as z:
            for k,sha in tasks.items():
                p=out/k;p.mkdir()
                for name in ('config.json','body-contact.json','grasp.json','ik-parameters.npz'):
                    (p/name).write_bytes(z.read(k+'/'+name))
                r=json.loads((p/'config.json').read_text());assert r['motion']['sha256']==sha
                assert hashlib.sha256((p/'ik-parameters.npz').read_bytes()).hexdigest()==r['fitted_parameters']['sha256']
        (out/'motions.json').write_text(json.dumps(tasks,sort_keys=True))
        archive=out/'configs.tar';key=hashlib.sha256((out/'motions.json').read_bytes()).hexdigest()[:16]
        with tarfile.open(archive,'w') as t:
            for k in tasks:t.add(out/k,arcname=k)
            t.add(out/'motions.json',arcname='motions.json')
        remote='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-body-contact'
        script="""set -eu
cd "$1"; dst="registered/$2"; mkdir -p registered
t=$(mktemp -d registered/.stage-XXXXXXXX)
trap 'rm -rf -- "$t"' EXIT
tar xf - -C "$t"
python3 - "$t" <<'PYTHON'
from pathlib import Path
import json,hashlib,sys,os
tmp=Path(sys.argv[1])
for k,h in json.loads((tmp/'motions.json').read_text()).items():
 p=Path('final')/k;assert hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest()==h,k
 os.link(p/'worker.npz',tmp/k/'worker.npz')
 cfg=json.loads((tmp/k/'config.json').read_text())
 for v,row in cfg['views'].items():
  j=Path('review')/v/k
  assert json.loads((j/'render.json').read_text())['output_sha256']==row['video_sha256']
  dest=tmp/k/'views'/v;dest.mkdir(parents=True)
  for name in ('pair.mp4','extrinsics.npz','input.json','render.json'):os.link(j/name,dest/name)
PYTHON
if ! test -e "$dst"; then mv "$t" "$dst"; fi
ln -s "$2" "registered/.current-$2"; mv -Tf "registered/.current-$2" registered/current
"""
        import shlex
        cmd='bash -c '+shlex.quote(script)+' -- '+shlex.quote(remote)+' '+shlex.quote(key)
        with archive.open('rb') as f:subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','aliyun',cmd],stdin=f,check=True)
        print('Registered',len(tasks),'task configurations and exact motions in',remote+'/registered/'+key)
if __name__=='__main__':register(Path(sys.argv[1]))
