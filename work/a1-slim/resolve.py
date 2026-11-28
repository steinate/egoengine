"""Rebuild the frozen per-task IK correction on its verified pre-IK Worker motion."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def array_sha(a):
    h=hashlib.sha256();h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(np.ascontiguousarray(a).tobytes());return h.hexdigest()
def apply(seed,params):
    out={name:value.copy() for name,value in seed.items()}
    out['local'][:,params['joint_indices']]=params['fitted_transforms']
    for name in params:
        if name.startswith('replace_'):out[name[8:]]=params[name]
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('task');ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();folder=Path(__file__).resolve().parent/a.task;config=json.loads((folder/'config.json').read_text())
    if hashlib.sha256(a.source.read_bytes()).hexdigest()!=config['source_sha256']:raise ValueError('The pre-IK input does not match the task configuration.')
    with np.load(a.source) as src,np.load(folder/'ik-parameters.npz') as coeff:out=apply(src,coeff)
    if {k:array_sha(v) for k,v in out.items()}!=config['fitted_parameters']['result_arrays']:raise ValueError('The reconstructed solution differs from the published Worker motion.')
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open('xb') as f:np.savez_compressed(f,**out)
if __name__=='__main__':main()
