"""Keep the verified trajectories for each hand when distinct grasp solutions are preferable."""
from audit import *
from transport import sha
root=Path.home()/'Documents/Codex/artifacts';cache=root/'a1-slender-grip';h=np.load(root/'a1-renderpeople-sample/prior.npz')
key='store_the_toothbrushes_part1'
selection={'L':'tempo','R':'surface'}
z=dict(np.load(root/'a1-camera-release/release/final'/key/'worker.npz'))
cfg=None;events=[]
for side,method in selection.items():
 p=cache/method/key;src=np.load(p/'worker.npz')
 joints=[j for j,n in enumerate(h['names']) if n.split('/')[-1].startswith(side+'_') and j>=49]
 z['local'][:,joints]=src['local'][:,joints]
 cfg=json.loads((p/'verified.json').read_text())
 for ev in cfg['events']:
    if ev['source']['side']==side:events.append(ev)
out=cache/'sides'/key;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**z)
cfg.update(events=events,worker=sha(out/'worker.npz'),methods_by_side=selection);(out/'verified.json').write_text(json.dumps(cfg))
