"""Recover the exact solver revisions recorded by the pilot configurations."""
import hashlib
import itertools
from pathlib import Path

folder=Path(__file__).resolve().parent
def versions(name):
    current=(folder/name).read_text()
    if name=='auditgeom.py':
        yield current.replace('\n\nimport numpy', "\nfrom omni.isaac.kit import SimulationApp\napp=SimulationApp({'headless':True})\nimport numpy")
    if name=='solve.py':
        for keep_stage, keep_cloth, support in itertools.product([True,False],repeat=3):
            s=current
            if not keep_stage:s=s.replace('def at(f,stage=st):','def at(f):')
            if not keep_cloth:s=s.replace('case[j]=(st,cloth, np.array','case[j]=(cloth, np.array').replace('stage,cloth,faces=case[j]','cloth,faces=case[j]')
            if not support:s=s.replace(" and not ons[j].get('one')","")
            yield s
    yield current
def write(z,configs):
    wanted={}
    for c in configs:
        row=c.get('refit',{}).get('solver_sha256',{})
        if isinstance(row,dict):
            for k,sha in row.items():wanted.setdefault(k,set()).add(sha)
    for k,hashes in wanted.items():
        if not (folder/k).exists():continue
        missing=set(hashes)
        for s in versions(k):
            key=hashlib.sha256(s.encode()).hexdigest()
            if key in missing:
                z.writestr('solver-snapshots/'+key+'/'+k,s);missing.remove(key)
        if missing:raise ValueError((k,missing))
