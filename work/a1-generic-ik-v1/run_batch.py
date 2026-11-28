"""Immutable offline batch entry point. Never touches the published gallery.

Prepare and solve all episodes with a copied, hash-locked rule/source revision.
Use a new --output directory for every revision. No episode override flags.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-python',type=Path,required=True)
    p.add_argument('--ik-python',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Output already exists; use a new batch directory')
    root=Path(__file__).resolve().parent
    code=a.output/'code';code.mkdir(parents=True)
    hashes={}
    for path in sorted(root.iterdir()):
        if path.suffix not in ('.py','.json','.txt','.md'):continue
        shutil.copyfile(path,code/path.name)
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    rule=json.loads((code/'rule.json').read_text())
    receipt=dict(code=hashes,rule=rule,start_unix_s=time.time(),status='running',
                 prepare_python=str(a.prepare_python),ik_python=str(a.ik_python),run=str(a.run))
    manifest=a.output/'batch.json'
    manifest.write_text(json.dumps(receipt,indent=2))
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    try:
        for python,script in [(a.prepare_python,'prepare.py'),(a.ik_python,'solve.py'),(a.ik_python,'verify.py')]:
            with (a.output/(script+'.log')).open('w') as log:
                subprocess.run([str(python),str(code/script),'--run',str(a.run),'--output',str(a.output)],
                               env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        results={ep:json.loads((a.output/ep/'human/verification.json').read_text()) for ep in rule['episodes']}
        receipt['results']=results
        receipt['status']='geometry_pass_visual_pending' if all(r['geometry_pass'] for r in results.values()) else 'geometry_rejected'
    except Exception as exc:
        receipt.update(status='execution_failed',error=str(exc))
        raise
    finally:
        receipt['wall_seconds']=time.time()-receipt['start_unix_s']
        manifest.write_text(json.dumps(receipt,indent=2))
    print(receipt['status'])


if __name__=='__main__':
    main()
