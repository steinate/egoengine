"""Build a local release overlay without changing the previous motions or clips."""
from pathlib import Path
import sys,os,shutil,json,hashlib
read=lambda p:json.loads(p.read_text())
base=Path.home()/'Documents/Codex/artifacts';prior=base/'a1-joint-replan';local=base/'a1-grasp-side';release=local/'release'
if not release.exists():shutil.copytree(prior,release,copy_function=os.link,ignore=shutil.ignore_patterns('*.html'))
def replace(f,d):
 d.parent.mkdir(parents=True,exist_ok=True);t=d.with_suffix(d.suffix+'.new');shutil.copy2(f,t);t.replace(d)
def update(path,key,data):
 rows=read(path);rows[key]=data;t=path.with_suffix('.new');t.write_text(json.dumps(rows,ensure_ascii=False));t.replace(path)
for spec in sys.argv[1:]:
 ver,k=spec.split('/');root=local/ver;src=root/'final'/k;dst=release/'final'/k
 v=read(src/'verify.json');pub=read(src/'publication.json');assert pub['release']['publish'] and not v['reasons'] and v['worker']==hashlib.sha256((src/'worker.npz').read_bytes()).hexdigest()
 for f in src.glob('*'):
    if f.name in ('publication.json','source.json'):continue
    replace(f,dst/f.name)
 for parent in (root/'review').iterdir():
    if not (parent/k).exists():continue
    for f in (parent/k).glob('*'):
       if f.name in ('render.json','pair.mp4','extrinsics.npz','input.json'):replace(f,release/'review'/parent.name/k/f.name)
 for n in ('humeral','visibility','release'):update(release/(n+'.json'),k,pub[n])
