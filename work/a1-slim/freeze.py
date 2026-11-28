from pathlib import Path
import json,hashlib,sys
import numpy as np
from resolve import apply,array_sha
root=Path(__file__).resolve().parent
for f in (root/'provenance').glob('*/config.json'):
    c=json.loads(f.read_text());src=Path(c['source_motion']);final=root.parent/c['matched_motion_path']/'worker.npz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==c['source_sha256']
    with np.load(src) as a,np.load(final) as d:
        assert set(a)==set(d) and a['local'].shape==d['local'].shape
        ids=np.flatnonzero((a['local']!=d['local']).any(axis=(0,2,3)));params={'joint_indices':ids,'fitted_transforms':d['local'][:,ids]}
        for name in d:
            if name!='local' and not np.array_equal(a[name],d[name]):params['replace_'+name]=d[name]
        p=f.with_name('ik-parameters.npz');np.savez_compressed(p,**params)
        with np.load(p) as z:rebuilt=apply(a,z)
        for name in d:np.testing.assert_array_equal(d[name],rebuilt[name])
        c['fitted_parameters']=dict(file='ik-parameters.npz',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),result_arrays={n:array_sha(d[n]) for n in d},native_joint_indices=ids.tolist())
    f.write_text(json.dumps(c,ensure_ascii=False))
print('Verified parameter reconstruction for',len(list((root/'provenance').glob('*/ik-parameters.npz'))),'tasks.')
