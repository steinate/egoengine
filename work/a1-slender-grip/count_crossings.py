from audit import *
import sys
root=Path.home()/'Documents/Codex/artifacts';cache=root/'a1-slender-grip';h=np.load(root/'a1-renderpeople-sample/prior.npz')
for k in sys.argv[1:]:
 p=cache/'final'/k;cfg=json.loads((p/'config.json').read_text());z=np.load(p/'worker.npz');g=fk(z['local'],h['parents'],z['world_transform'])
 source=json.loads((root/'a1-camera-release/release/final'/k/'config.json').read_text())
 for side,report in cfg['whole_episode_index_middle'].items():
    active=np.ones(len(g),bool);sk=Skin(cache/f'a1-slender-grip/skin-{side}.npz',h,side)
    obj={ev['source']['object'] for ev in cfg['events'] if ev['source']['side']==side}
    for ev in source['interaction_windows']:
        if ev['side']==side and ev['object'] not in obj:
            b=ev.get('begin',ev.get('start'));e=ev.get('end',ev.get('end_exclusive'));active[max(0,b-18):e+18]=False
    bad=[]
    for f in np.flatnonzero(active):
        v=sk.points(g[f])
        if hits(v[sk.faces[1]],v[sk.faces[2]]):bad.append(int(f))
    report.update(after=len(bad),bad=bad,frames_checked=int(active.sum()))
 print(k,[(j,v['after']) for j,v in cfg['whole_episode_index_middle'].items()],flush=True)
 (p/'config.json').write_text(json.dumps(cfg,indent=2))
