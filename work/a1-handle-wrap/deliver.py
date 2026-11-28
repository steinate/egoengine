import sys
keys=[x for x in sys.argv[1:] if x.startswith('pour_water')]
from bake import *
from accept import check,render
from frame_visibility import examine
for k in keys:
    d=folder/v/k;cfg=read(d/'config.json');ev=read(d/'support.json');fail=check(k,v)
    print(k,fail,ev,flush=True)
    assert not fail and ev['opposed_frames']>=.98*ev['frames'] and ev['outer_palm_median_mm2']>10
    cfg.update(handle_contact=ev,baseline=read(here/k/'original/support.json'),pad_visibility=examine((k,v))[1]);(d/'config.json').write_text(json.dumps(cfg))
render([(k,v) for k in keys])
