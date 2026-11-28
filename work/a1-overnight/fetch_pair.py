"""Acquire a remotely verified render and check its source fingerprints before viewing it."""
from sync import *
def fetch(k,v):
    if any(not arg.replace('_','').isalnum() for arg in (k,v)):raise ValueError('invalid task or version')
    d=Path('media')/v/k
    extract('test -s '+str(d/'verified.json')+' && find '+str(d)+" -type f ! -name '*.log' ! -name '*.txt' -print0 | tar cf - --null -T -")
    sys.path.insert(0,str(HERE.parent/'a1-all-grasps'));from compose import make
    make(ART/d/'verified.json')
if __name__=='__main__':fetch(*sys.argv[1:])
