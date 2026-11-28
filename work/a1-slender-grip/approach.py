"""Count visible hand mesh intersections during the approach and release."""
from audit import *
import sys
root=Path.home()/'Documents/Codex/artifacts'
c=root/'a1-slender-grip';h=np.load(root/'a1-renderpeople-sample/prior.npz')
for which in sys.argv[1:]:
 for d in (c/which).glob('*/config.json'):
    cfg=json.loads(d.read_text());p=d.parent
    z=np.load(p/'worker.npz');g=fk(z['local'],h['parents'],z['world_transform'])
    for side in {ev['source']['side'] for ev in cfg['events']}:
        sk=Skin(c/f'a1-slender-grip/skin-{side}.npz',h,side);near=set();hold=set()
        for ev in cfg['events']:
            row=ev['source']
            if row['side']!=side:continue
            b,e=row['start'],row['stop'];near.update(range(max(0,b-24),min(e+24,len(g))));hold.update(range(b,e))
        bad=[]
        for f in sorted(near-hold):
            v=sk.points(g[f])
            if hits(v[sk.faces[1]],v[sk.faces[2]]):bad.append(f)
        print(which,p.name,side,len(bad),bad[:3],bad[-3:],flush=True)
