"""Render private review videos, checking the frozen renderer and every receipt."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    expected={'render.py':'07d6a97b60132df640dd72c05fdaab846d95808e7f9023c5545659a84a1c6edb',
              'worker_skin.py':'9ff975fd5f8da7d2c09530e47864ec33593e53059c532c432b262e9061c5f4e3'}
    for name,digest in expected.items():
        if sha(a.run/'a1-camera-release'/name)!=digest:
            raise RuntimeError('Renderer changed: '+name)
    b=json.loads((a.output/'batch.json').read_text())
    if b['status'] in ('running','execution_failed'):
        raise RuntimeError('Solve and verification must finish first')
    dirs=[a.output/ep/'human'/v for ep in b['rule']['episodes'] for v in ('ego','front')]
    with (a.output/'render.log').open('w') as log:
        subprocess.run(['bash',str(a.run/'run_env41.sh'),str(a.run/'a1-camera-release/render.py'),
                        *map(str,dirs)],stdout=log,stderr=subprocess.STDOUT,check=True)
    # The upstream renderer can catch individual failures; never trust exit code alone.
    for d in dirs:
        receipt=json.loads((d/'render.json').read_text())
        info=json.loads((d/'input.json').read_text())
        signature=[sha(Path(info['worker'])),sha(d/'extrinsics.npz'),sha(Path(info['stage'])),sha(Path(info['robot']))]
        assert receipt['inputs']==signature
        assert receipt['frames']==info['frames']
        assert receipt['output_sha256']==sha(d/'pair.mp4')
        assert receipt['max_camera_matrix_error']<1e-7
        assert receipt['max_pts_error_s']<.001
    subprocess.run([sys.executable,str(Path(__file__).with_name('compose.py')),
                    '--run',str(a.run),'--output',str(a.output)],check=True)
    (a.output/'render-batch.json').write_text(json.dumps(dict(renderer=expected,
        status='rendered_private_review_not_approved',views=[str(d) for d in dirs]),indent=2))


if __name__=='__main__':main()
