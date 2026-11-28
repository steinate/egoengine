import json
import pickle
from pathlib import Path

import lmdb
import numpy as np


def describe(x, path=''):
    if isinstance(x, dict):
        out = {}
        for key, value in x.items():
            out.update(describe(value, path + '/' + str(key)))
        return out
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], dict):
        return describe(x[0], path+'[0]')
    return {path: list(getattr(x, 'shape', ())) or type(x).__name__}


root=Path(__file__).resolve().parent
items=json.loads((root/'inputs.json').read_text())
out={}
for k,views in items.items():
    if not k.startswith(('pour_', 'watering_')): continue
    m=next(iter(views.values())); directory=Path(m['raw'])
    env=lmdb.open(str(directory/'lmdb'),readonly=True,lock=False,readahead=False)
    with env.begin() as tx:
        keys=[s.decode() for s in tx.cursor().iternext(values=False) if not s.startswith(b'images.')]
        schema={}
        for name in ('json_data','meta_info'):
            b=tx.get(name.encode())
            if b: schema.update(describe(pickle.loads(b), name))
    env.close()
    metadata=directory/'meta_info.pkl'
    if metadata.exists():schema.update(describe(pickle.loads(metadata.read_bytes()),'meta_info_file'))
    out[k]=dict(keys=keys,schema=schema,raw=str(directory))
    print(k,len(keys),[s for s in keys if any(n in s.lower() for n in ('particle','water','fluid','liquid'))],flush=True)
(root/'fluid_inventory.json').write_text(json.dumps(out))
