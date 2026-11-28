"""Run hand-driven free-flight tests for each exported airborne section; keep all test outcomes."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,time,subprocess,json,fcntl,hashlib
import numpy as np
from sync import ART,HERE,ROOT,SSH,extract
sys.path.insert(0,str(HERE.parent/'a1-all-grasps'))
from passive_local import module
def check(p):
    z=dict(np.load(p));meta=json.loads(p.with_name('meta.json').read_text());out={}
    for mass in meta['assumed_mass_kg']:
        for mu in (.45,.65):
            r=module.simulate(dict(z,mass=np.array(mass)),mu=mu,stage='hold')
            out[f'{mass}-{mu}']=r
    rec=dict(**meta,trials=out,probe_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),simulator_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())
    f=p.with_name('result.json');t=f.with_suffix('.new');t.write_text(json.dumps(rec));t.replace(f)
    print(meta['key'],meta['variant'],meta['event'],[v['passed'] for v in out.values()],flush=True)
def collect():
    q=subprocess.run(SSH+['cd '+ROOT+" && python3 -"],input="""import pathlib,json
from night_run import active
p=pathlib.Path('airborne');print(json.dumps([[(str(f.parent),json.loads(f.read_text())['worker']) for f in p.glob('*/*/*/meta.json')],active('carry_probe.py')]))""",capture_output=True,text=True,check=True,timeout=20)
    rows,running=json.loads(q.stdout);jobs=[]
    for name,worker in rows:
        d=Path(name)
        if len(d.parts)!=4 or not all(t.replace('_','').isalnum() for t in d.parts):raise ValueError(name)
        result=ART/d/'result.json'
        if result.exists() and json.loads(result.read_text())['worker']==worker:continue
        extract('tar cf - '+name+'/meta.json '+name+'/probe.npz');jobs.append(ART/d/'probe.npz')
    if jobs:
        with ProcessPoolExecutor(3) as pool:list(pool.map(check,jobs))
    return running
if __name__=='__main__':
    with (ART/'airborne-local.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        until=time.monotonic()+10*3600
        while time.monotonic()<until:
            try:
                if not collect():break
            except (subprocess.SubprocessError,OSError) as error:print(error,flush=True)
            time.sleep(35)
