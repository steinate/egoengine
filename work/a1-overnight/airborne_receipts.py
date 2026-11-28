"""Propagate independently simulated failures so they cannot be selected again on the renderer."""
from sync import ART,ROOT,SSH,HERE
import json,subprocess
def send():
    mapping={}
    for p in ART.glob('airborne/*/*/*/result.json'):
        r=json.loads(p.read_text())
        if not r['trials']['0.05-0.65']['passed']:mapping.setdefault(r['key'],set()).add(r['worker'])
    result=json.dumps({k:sorted(vals) for k,vals in sorted(mapping.items())})
    p=ART/'failed-airborne.json'
    if p.exists() and p.read_text()==result:return
    subprocess.run(SSH+['cd '+ROOT+' && cat >failed-airborne.tmp && mv failed-airborne.tmp failed-airborne.json'],check=True,input=result,text=True,timeout=20);p.write_text(result)
if __name__=='__main__':send()
