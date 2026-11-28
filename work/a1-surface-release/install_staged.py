"""Verify the exact staged media/config bundle, then replace the Downloads release files."""
import hashlib,json,os,shutil,subprocess,tempfile,zipfile,shlex
from pathlib import Path
home=Path.home();stage=home/'Documents/Codex/artifacts/a1-contact-refit-review/publication';dest=home/'Downloads'
main='InternData-A1-三视角同步审阅.html';report='InternData-A1-90项三视角质检';kit='InternData-A1-接触修复复现包.zip';ledger='InternData-A1-31项穿模复验.json'
R='/mnt/data/pengjiaqi/egoengine-workspace/run'
verify="""import pathlib,tempfile,sys,subprocess,zipfile,io,json
with tempfile.TemporaryDirectory(prefix='a1-verify-archive-',dir='/dev/shm') as d:
 with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
    assert z.testzip() is None
    z.extractall(d)
 p=subprocess.run(['bash',%r+'/a1-contact-refit/offline.sh',d+'/verify_bundle.py','--run-root',%r],capture_output=True,text=True)
 print(p.stdout.splitlines()[-1] if p.stdout else p.stderr[-800:])
 sys.exit(p.returncode)
"""%(R,R)
with (stage/kit).open('rb') as archive:
 result=subprocess.run(['ssh','-p','837','root@123.57.187.96','python3 -c '+shlex.quote(verify)],stdin=archive,capture_output=True,text=True,check=True)
 assert json.loads(result.stdout.strip())=={'verified':90,'errors':{}},result.stdout
 print(result.stdout,flush=True)
paths=[kit,report+'.json',ledger,report+'.html',main]
assert (dest/main).is_file()
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
with tempfile.TemporaryDirectory(dir=dest,prefix='.a1-verified-publication-') as td:
 for n in paths:
    tmp=Path(td)/n;shutil.copy2(stage/n,tmp);assert digest(tmp)==digest(stage/n)
 for n in paths:os.replace(Path(td)/n,dest/n)
print('Installed',len(paths),'files.',flush=True)
