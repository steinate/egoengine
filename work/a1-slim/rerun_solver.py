"""Re-execute a shaft task's terminal IK pass from its archived native seed and parameters."""
import argparse,json,hashlib,shutil,subprocess,tempfile
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('--run',required=True,type=Path);p.add_argument('--out',required=True,type=Path);arg=p.parse_args()
    bundle=Path(__file__).resolve().parent;folder=bundle/arg.task;cfg=json.loads((folder/'config.json').read_text());recipe=json.loads((folder/'recipe.json').read_text());run=arg.run.resolve();obj=run/'a1-hoi-quality'/arg.task/'objects'/cfg['solver']['parameters']['object']/'tri.npz'
    if hashlib.sha256(obj.read_bytes()).hexdigest()!=cfg['solver']['parameters']['mesh_sha256']:raise ValueError('Object mesh differs from published configuration')
    if arg.out.exists():raise FileExistsError(arg.out)
    with tempfile.TemporaryDirectory(prefix='.worker-solve-',dir=run) as name:
        scratch=Path(name)
        for f in (bundle/'code/a1-slim').glob('*.py'):shutil.copy2(f,scratch/f.name)
        dest=scratch/'seed/final'/arg.task;dest.mkdir(parents=True)
        for f,sha in recipe['initial_files'].items():
            src=folder/'solver-input'/f
            if hashlib.sha256(src.read_bytes()).hexdigest()!=sha:raise ValueError('Wrong solver input '+f)
            shutil.copy2(src,dest/f)
        subprocess.run(['bash',str(run/'a1-hoi-refinement/runtime.sh'),str(scratch/recipe['final_solver']),arg.task,'seed','resolved'],cwd=run,check=True)
        worker=scratch/'resolved/final'/arg.task/'worker.npz'
        with np.load(worker) as got,np.load(folder/'worker.npz') as expected:
            for key in expected:
                if np.issubdtype(expected[key].dtype,np.floating):np.testing.assert_allclose(got[key],expected[key],atol=1e-5,rtol=1e-6)
                else:np.testing.assert_array_equal(got[key],expected[key])
        arg.out.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(worker,arg.out)
if __name__=='__main__':main()
