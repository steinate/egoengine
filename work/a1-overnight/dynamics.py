"""Download finished probes incrementally and evaluate their exact native poses on the Mac."""
import sys,time,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from sync import ART,HERE,SSH,ROOT,extract
import subprocess
sys.path.insert(0,str(HERE.parent/'a1-all-grasps'))
from passive_local import test
def run():
    end=time.monotonic()+10*3600
    while time.monotonic()<end:
        raw=subprocess.check_output(SSH+['cd '+ROOT+" && find pressure -name meta.json"],text=True)
        jobs=[]
        for ln in raw.splitlines():
            d=Path(ln).parent
            if len(d.parts)!=3 or not all(a.replace('-','').replace('_','').isalnum() for a in d.parts):raise RuntimeError(ln)
            if (ART/d/'result.json').exists():continue
            if not (ART/d/'probe.npz').exists():extract('tar cf - '+str(d/'meta.json')+' '+str(d/'probe.npz'))
            jobs.append(ART/d/'probe.npz')
        if jobs:
            with ProcessPoolExecutor(3) as pool:list(pool.map(test,jobs))
            results={str(p.relative_to(ART/'pressure')):json.loads(p.read_text()) for p in (ART/'pressure').glob('*/*/result.json')}
            file=ART/'pressure_results.json';file.write_text(json.dumps(results,indent=2))
            subprocess.run(['scp','-q','-o','ProxyJump=none','-o','ControlPath=/tmp/a1-overnight-%C',str(file),'aliyun:'+ROOT+'/pressure_results.json'],check=True)
        if len(list((ART/'pressure').glob('*/*/result.json')))>=36:break
        time.sleep(36)
if __name__=='__main__':run()
