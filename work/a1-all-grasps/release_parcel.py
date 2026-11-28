"""Render the selected parcel motion only after geometry and smoothness checks."""
from accept import root,check,render,sha,load
from pathlib import Path
from shutil import copy2
import json
key='pick_the_package_on_conveyor';variant='parcel_glide'
def choose():
    available=[]
    for v in ['parcel_align_100_6','parcel_landing','parcel_corridor_95_4','parcel_corridor_65_4']:
        d=root/v/key
        if check(key,v) or not (d/'smoothness.json').exists():continue
        m=load(d/'smoothness.json')
        if m['after_deep_approach'] or m['hold_peak_mm']>=4:continue
        after,before=m['after'],m['before']
        if any(after[n]['contact']['step_deg']>before[n]['contact']['step_deg']*.85 for n in after):continue
        available.append((after['Hand']['contact']['step_deg'],v))
    if not available:raise RuntimeError('No checked landing')
    return min(available)[1]
def main():
    v=choose();src=root/v/key;dest=root/variant/key;dest.mkdir(exist_ok=True,parents=True);copy2(src/'worker.npz',dest/'worker.npz')
    measurements=load(src/'smoothness.json');measurements['visible']['variant']=variant
    chain=['finalfit','parcel_smooth_12','parcel_soft_contact','parcel_corridor_95_4' if v.startswith('parcel_align_') or v=='parcel_landing' else v]
    if v.startswith('parcel_align_'):
        chain.extend(['parcel_landing',v])
    elif v=='parcel_landing':chain.append(v)
    cfg=dict(key=key,chosen=v,recipe={n:load(root/n/key/'config.json') for n in chain},worker_sha256=sha(dest/'worker.npz'),smoothness=measurements)
    (dest/'config.json').write_text(json.dumps(cfg))
    copy2(root/v/(key+'.json'),root/variant/(key+'.json'));gm=load(root/'gates'/v/(key+'.json'));gm['variant']=variant;gd=root/'gates'/variant;gd.mkdir(exist_ok=True,parents=True);(gd/(key+'.json')).write_text(json.dumps(gm))
    assert check(key,variant)==[];print(v,flush=True);render([(key,variant)])
if __name__=='__main__':main()
