"""Transfer only finalized outputs and verified metadata over the direct SSH connection."""
import io,json,shlex,subprocess,tarfile,sys
from pathlib import Path
root=Path('/Users/steinate/Documents/Codex/artifacts/a1-recorded-camera')
remote='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-recorded-camera'
ssh=['ssh','-o','ProxyJump=none','-o','BatchMode=yes','-o','ConnectTimeout=12','ego-data']
code="""import os,sys,tarfile,json
from pathlib import Path
os.chdir(sys.argv[1]);have=json.load(sys.stdin)
with tarfile.open(mode='w|',fileobj=sys.stdout.buffer) as t:
 for f in [Path('tasks.json'),Path('plan.json'),Path('body-view.json'),*(f for group in ['tasks','aligned','eyes'] for name in ['input.json','extrinsics.npz','render.json'] for f in sorted(Path(group).glob('*/'+name)))]:
  files=[f]
  if f.name=='render.json':files=[f.with_name('pair.mp4'),f]
  for p in files:
   if p.is_file() and have.get(str(p),[None,0])[0]!=p.stat().st_size:
    t.add(p,arcname=str(p),recursive=False)
"""
def sync():
 import os
 root.mkdir(exist_ok=True,parents=True)
 ledger=root/'download-sizes.json';saved=json.loads(ledger.read_text()) if ledger.exists() else {}
 saved={p:v for p,v in saved.items() if (root/p).is_file() and (root/p).stat().st_size==v[0]}
 cmd='python3 -c '+shlex.quote(code)+' '+shlex.quote(remote)
 with subprocess.Popen(ssh+[cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as pr:
  pr.stdin.write(json.dumps(saved).encode());pr.stdin.close()
  with tarfile.open(mode='r|',fileobj=pr.stdout) as t:
   for m in t:
    k=Path(m.name)
    if k.is_absolute() or '..' in k.parts or not m.isfile(): raise ValueError(k)
    p=root/k;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.incoming')
    inp=t.extractfile(m)
    with tmp.open('wb') as out:
     while block:=inp.read(1024*256):out.write(block)
    assert tmp.stat().st_size==m.size
    tmp.replace(p);saved[str(k)]=[m.size,int(float(m.mtime)*1e9)]
    # Prefer decimal PAX mtime to float conversion to preserve source precision.
    from decimal import Decimal
    if 'mtime' in m.pax_headers:saved[str(k)][1]=int(Decimal(m.pax_headers['mtime'])*1000000000)
    ledger.with_suffix('.tmp').write_text(json.dumps(saved));ledger.with_suffix('.tmp').replace(ledger)
  if pr.wait():raise RuntimeError('transfer interrupted')
if __name__=='__main__':sync()
