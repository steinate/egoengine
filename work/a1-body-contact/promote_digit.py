"""Archive the former verified arm fit and render every camera with the accepted finger fit."""
from stage import *
import fcntl
def promote(k,number,candidate=False):
    lock=(root/'.stage.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    src=root/('candidates' if candidate else 'digit-fits')/str(number)/k;q=read(src/'check.json')
    assert q['ok'] and q['target_surface_validation']['depth_check'] and q['target_surface_validation']['grasp_check']
    dr=root/'final'/k
    if read(dr/'check.json')['worker']==q['worker']:return
    backup=root/'before-digits'/k
    if backup.exists():backup=backup.with_name(k+'-'+read(dr/'check.json')['worker'][:12])
    backup.mkdir(parents=True,exist_ok=True)
    for p in (root/'review').glob('*/'+k):
        assert not (p/'claim').exists()
        p.rename(backup/p.parent.name)
    dr.rename(backup/'pose')
    cand=root/'candidates'/str(number)/k;cand.parent.mkdir(exist_ok=True,parents=True)
    if not cand.exists():shutil.copytree(src,cand)
    stage(cand)
if __name__=='__main__':promote(sys.argv[1],int(sys.argv[2]),len(sys.argv)>3)
