"""Materialize only the candidate being replayed and use permanent input paths in render receipts."""
from pathlib import Path
import json,sys,subprocess,shlex
from stage import R,ssh
from tempfile import TemporaryFile
import tarfile
A=Path.home()/'Documents/Codex/artifacts/a1-contact-refit-review'
def copy(v,k):
 version='a1-contact-refit-v'+str(v)
 code="""import os,shutil,hashlib,json,sys,tarfile
from pathlib import Path
permanent=Path(%r);scratch=Path('/dev/shm/a1-eleven-stage/run');v=%r;k=%r;src=scratch/v;dest=permanent/v;dest.mkdir(exist_ok=True)
files=[p.relative_to(src) for p in src.glob('*') if p.is_file() and p.suffix in ('.py','.json','.sh') and not p.name.endswith('.projection.json')]
files+= [p.relative_to(src) for p in (src/'smooth'/k).rglob('*') if p.is_file() and p.name not in ('pair.mp4','render.json')]
files+= [p.relative_to(src) for sub in ('arm','result','onsets','housing','body','tablemesh','scores') for p in (src/sub).glob(k+'.*')]
for name in files:
 a=src/name;b=dest/name;b.parent.mkdir(parents=True,exist_ok=True);data=a.read_bytes()
 if a.suffix=='.json':data=data.replace(str(scratch).encode(),str(permanent).encode())
 if not b.exists() or b.read_bytes()!=data:
    tmp=b.with_suffix(b.suffix+'.part');tmp.write_bytes(data)
    if tmp.read_bytes()!=data:raise OSError('incomplete write '+str(b))
    os.replace(tmp,b)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tf:
 for name in files:tf.add(dest/name,arcname=str(Path(v)/name))
"""%(R,version,k)
 with TemporaryFile() as f:
    subprocess.run(ssh+['python3 -'],input=code.encode(),stdout=f,check=True);f.seek(0)
    with tarfile.open(fileobj=f) as t:t.extractall(A)
 d=A/'surface-release/source'/version;d.mkdir(exist_ok=True)
 import shutil
 for p in (A/version).iterdir():
    if p.is_file() and p.suffix in ('.py','.json','.sh'):shutil.copyfile(p,d/p.name)
if __name__=='__main__':copy(int(sys.argv[1]),sys.argv[2])
