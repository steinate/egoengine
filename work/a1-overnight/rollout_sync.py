"""Collect exact skinned collision rigs for the passive test after pose-search approximations."""
from sync import ART,HERE,ROOT,SSH,extract
import hashlib,subprocess,json,sys,fcntl,time
from concurrent.futures import ProcessPoolExecutor
def execute():
    rc=subprocess.run(SSH+["cd "+ROOT+" && find passive -name meta.json | sort"],check=True,capture_output=True,text=True)
    for n in rc.stdout.splitlines():
        d=n.split('/')
        if len(d)!=4 or d[1] not in ('overnight_rollout','overnight_rollout_fine','overnight_rollout_contact','overnight_hook'):continue
        v,k=d[1:3];assert k.replace('_','').isalnum()
        dest=ART/'passive'/v/k
        if (dest/'result.json').is_file():continue
        extract('tar cf - '+str('/'.join(d[:-1]))+'/probe.npz '+n)
        subprocess.run(['bash','/tmp/grasp-load-shell','-c','import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from passive_local import test;test(Path(sys.argv[2]))',str(HERE.parent/'a1-all-grasps'),str(dest/'probe.npz')],check=True)
    env=['bash','/tmp/grasp-load-shell']
    for script in ['airborne_local.py','airborne_speed.py','airborne_receipts.py']:subprocess.run(env+[str(HERE/script)],check=True)
if __name__=='__main__':
    with (ART/'rollout-follow.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cycle in range(200):
            try:execute()
            except Exception as exc:print(repr(exc),flush=True)
            time.sleep(100)
