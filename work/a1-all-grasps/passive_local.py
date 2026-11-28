from pathlib import Path
import sys,json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import importlib.util
code=Path(__file__).resolve().parents[1]/'a1-basic-review/quality/dynamic_passive.py'
module=importlib.util.module_from_spec(spec:=importlib.util.spec_from_file_location('passive_solver',code));spec.loader.exec_module(module)
def test(p):
    meta=json.loads(p.with_name('meta.json').read_text());z=dict(np.load(p))
    result=module.simulate(z,stage='full',mechanism=meta['mechanism'])
    p.with_name('result.json').write_text(json.dumps(dict(**meta,result=result),indent=2))
    print(meta['key'],result['passed'],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(test,Path(sys.argv[1]).glob('*/probe.npz')))
