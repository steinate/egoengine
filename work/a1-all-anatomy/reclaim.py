"""Move only superseded scratch video files into the local run cache, retaining verified recovery copies."""
from prepare import A,remote
import hashlib,json,subprocess,tarfile,os
from pathlib import Path
ssh=['ssh','-o','ControlPath=/tmp/a1-full-%C','-o','ConnectTimeout=10','aliyun']
def call(src,payload=None):
    return subprocess.check_output(ssh+['cd '+remote+' && python3 -c '+__import__('shlex').quote(src)],input=payload)
listing=call("""import hashlib,json,pathlib
r=pathlib.Path('.');files={}
for row in json.loads((r/'index.json').read_bytes()):
 k=row['key'];best=next(d for d in [r/'posture',r/'release',r/'final'] if (d/k/'analysis.json').exists())
 for d in [r,r/'final',r/'release']:
  if d==best:continue
  for v in [row['recorded_view'],'front']:
   p=d/k/v/'pair.mp4'
   if p.exists() and p.stat().st_size>0:files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps(files))""")
files=json.loads(listing);archive=A/'scratch-recovery';archive.mkdir(exist_ok=True)
missing=[f for f,h in files.items() if not (archive/f).is_file() or hashlib.sha256((archive/f).read_bytes()).hexdigest()!=h]
if missing:
    proc=subprocess.Popen(ssh+['cd '+remote+' && tar cf - '+' '.join(missing)],stdout=subprocess.PIPE)
    with tarfile.open(mode='r|*',fileobj=proc.stdout) as tf:
        for obj in tf:
            assert obj.name in files and obj.isfile();raw=tf.extractfile(obj).read();assert hashlib.sha256(raw).hexdigest()==files[obj.name];p=archive/obj.name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(raw)
    proc.stdout.close();assert proc.wait()==0
assert all(hashlib.sha256((archive/f).read_bytes()).hexdigest()==h for f,h in files.items())
record=archive/'manifest.json';old=json.loads(record.read_bytes()) if record.exists() else {};old.update(files);record.write_text(json.dumps(old))
print('verified locally',len(files),flush=True)
print(call("""import pathlib,sys,json,hashlib
r=pathlib.Path.cwd();size=0
for name,h in json.load(sys.stdin).items():
 p=pathlib.Path(name);assert not p.is_absolute() and '..' not in p.parts and p.name=='pair.mp4' and len(p.parts) in (3,4)
 if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:continue
 size+=p.stat().st_size;p.unlink()
print(size)""",json.dumps(files).encode()).decode())
