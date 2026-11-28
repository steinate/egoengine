"""Collect each completed pair once. Publish the offline page after every scene passes."""
import time, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collect import rows,out,package,server
import json
scripts=Path(__file__).resolve().parents[1]
poll="""from pathlib import Path
import json
ready={}
for root in Path('.').iterdir():
    fin=root/'checked.json'
    if not fin.is_file() or not (root/'layout-check.json').is_file():continue
    r=json.loads(fin.read_text())
    a=json.loads((root/'layout-check.json').read_text())
    if r.get('revision')==2 and a.get('fit_token')==r['fit_token']==(root/'fit.json').stat().st_mtime_ns:ready[root.name]=r['fit_token']
print(json.dumps(ready))
"""
while True:
    try:
        ready=json.loads(subprocess.check_output(['ssh','-o','ConnectTimeout=10','ego-data','cd '+server+' && python3 -'],input=poll,text=True,timeout=35))
        complete=[]
        pending=[]
        for r in rows:
            k=r['key'];f=out/k/'evidence.json'
            if k not in ready:continue
            if f.exists() and json.loads(f.read_text())['projection'].get('fit_token')==ready[k]:complete.append(k)
            else:pending.append(r)
        if len(complete)==len(rows):break
        with ThreadPoolExecutor(2) as pool:
            for future in as_completed([pool.submit(package,r) for r in pending]):
                try:future.result()
                except (subprocess.SubprocessError,OSError) as exc:print('retry transfer',exc,flush=True)
        if not pending:time.sleep(15)
    except (subprocess.SubprocessError,OSError,ValueError) as exc:
        print('retry connection',exc,flush=True);time.sleep(10)
subprocess.run([sys.executable,scripts/'build.py','--reuse-verified','--aligned'],check=True)
