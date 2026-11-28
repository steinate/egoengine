"""Recompute one task from its original Worker baseline on a provisioned Isaac Sim 4.1 host."""
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path
def carry(stage,key):
    sys.path.insert(0,str(stage/'a1-conveyor-grip'))
    import hold
    hold.C=stage/'a1-conveyor-grip'
    hold.R=stage/'carry-inputs'
    hold.run(key)
def link_dir(path,target):
    path.symlink_to(target.resolve(),target_is_directory=target.is_dir())
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('task');p.add_argument('--run',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();root=Path(__file__).resolve().parent;r=args.run.resolve();s=args.output.resolve();cfg=json.loads((root/args.task/'config.json').read_text())
    for rel,expected in cfg['solver_dependencies_sha256'].items():
        with (r/rel).open('rb') as f:
            h=hashlib.sha256()
            for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
        if h.hexdigest()!=expected:raise RuntimeError('Different input: '+rel)
    s.mkdir(exist_ok=False,parents=True);method=s/'a1-conveyor-grip';method.mkdir()
    for x in ('solve.py','geometry.py','tasks.json','check.py','hold.py','polish.py','finish.py','stance.py'):shutil.copy2(root/'methods/a1-conveyor-grip'/x,method/x)
    for name in ('a1-camera-release','a1-hoi-quality','a1-hoi-refinement','a1-articulation','a1-layout','a1-worker-five','human41'):link_dir(s/name,r/name)
    helpers=s/'a1-slender-grip';shutil.copytree(root/'methods/a1-slender-grip',helpers)
    for side in ('L','R'):link_dir(helpers/('skin-'+side+'.npz'),r/'a1-slender-grip'/('skin-'+side+'.npz'))
    for name in ('a1-layout','a1-hoi-quality'):link_dir(method/name,r/name)
    inputs=s/'carry-inputs';(inputs/'a1-renderpeople-sample').mkdir(parents=True)
    link_dir(inputs/'a1-renderpeople-sample/prior.npz',r/'human41/output/worker-mocap-prior.npz')
    (inputs/'a1-slender-grip').mkdir();link_dir(inputs/'a1-slender-grip/a1-slender-grip',helpers)
    original=json.loads((r/'a1-camera-release/published'/args.task/cfg['default_view']/'input.json').read_text())
    if original['worker_sha256']!=cfg['motion']['source_sha256']:raise RuntimeError('Published baseline has changed')
    command=['bash',str(r/'run_env41.sh')]
    for script in ('solve.py','carry','polish.py','finish.py'):
        call=[str(Path(__file__).resolve()),'--carry',str(s),args.task] if script=='carry' else [str(method/script),args.task]
        subprocess.run(command+call,cwd=r,check=True)
    if 'stance_adjustment' in cfg['ik']:
        subprocess.run(command+[str(Path(__file__).resolve()),'--stance',str(s)],cwd=r,check=True)
        print(method/'aligned'/args.task/'worker.npz')
    else:print(method/'final'/args.task/'worker.npz')
if __name__=='__main__':
    if sys.argv[1:2]==['--carry']:carry(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1:2]==['--stance']:
        stage=Path(sys.argv[2]);sys.path.insert(0,str(stage/'a1-conveyor-grip'));import stance
        stance.run(stage/'carry-inputs',stage/'a1-conveyor-grip')
    else:main()
