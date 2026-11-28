"""Pull committed airborne probes from the patch solver and test each exact pose with gravity."""
from airborne_local import check,extract,ART,SSH,ROOT
from airborne_inertia import test
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess,json,time,hashlib
def execute(p):
    expected=json.loads(p.with_name('meta.json').read_text())['worker'];dst=p.with_name('result.json')
    if not dst.exists() or json.loads(dst.read_text()).get('worker')!=expected:check(p)
    test(p)
def run():
    family='airborne/overnight_yielding_pads'
    while True:
        summary=subprocess.check_output(SSH+['cd '+ROOT+' && find '+family+" -name meta.json -print 2>/dev/null; pgrep -af '[p]ython3 -u pressure_patches.py' | head -1"],text=True)
        paths=[Path(p).parent for p in summary.splitlines() if p.startswith(family+'/')]
        for d in paths:
            if not (ART/d/'probe.npz').is_file():extract('tar cf - '+str(d/'meta.json')+' '+str(d/'probe.npz'))
        with ProcessPoolExecutor(3) as pool:list(pool.map(execute,[ART/d/'probe.npz' for d in paths]))
        if 'pressure_patches.py' not in summary:break
        time.sleep(24)
if __name__=='__main__':run()
