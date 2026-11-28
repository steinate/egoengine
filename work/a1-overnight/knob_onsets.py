"""Verify the settled free joint before contact on every dense-patch knob motion under consideration."""
from knob_skin import *
def task(k):
    if not specs[k]['windows'][0].get('object'):return
    model=rig(k)
    for p in (HERE/'knob_skin').glob('*/'+k+'.json'):
        if '1000-0.65-hand1' in read(p)['trials']:measure(k,p.parent.name,model,True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(task,[k for k in plan if 'hearth' in k]))
