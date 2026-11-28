"""Find a collision-free closure and release path without changing the loaded grasp."""
import sys
jobs=[k for k in sys.argv[1:] if k.startswith('pour_water')]
from bake import *
from itertools import product
def fix(k):
    c=context(k);d=folder/v/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'];base=c['z']['local'];s=c['s'];js=c['js'];sk=c['sk'];b=c['b'];e=c['ev']['end_exclusive'];settings=[]
    for left,right,opening in [(b-52,b,False),(e,min(len(x),e+43),True)]:
        f=np.arange(left,right);p=1-(f-e)/35 if opening else (f-(b-46))/44;orig=x[f].copy()
        def collision(y):
            g=fk(y,prior['parents'],z['world_transform'])
            return sum(bool(crossings(sk.points(m),sk,m,s)) for m in g)
        if not collision(orig):settings.append('native interpolation');continue
        best=None
        schedule=[(0,0,0,0)]+list(product([.45,.85,1.],[-.18,0,.18],[-.16,.16,0],[-.12,.12]))
        for relax,thumb,radial,ulnar in schedule:
            y=base[f].copy()
            for i,ids in enumerate(js):
                w=ease(p+(thumb if i==0 else radial if i<=2 else ulnar)*np.sin(np.pi*np.clip(p,0,1)))
                fingers(y,ids,np.array(cfg['digit_rotations'])[i],w)
                fingers(y,ids,prior['rest'][ids,:3,:3],relax*np.sin(np.pi*w)**2)
            y[:,[n for n in range(x.shape[1]) if n not in js]]=orig[:,[n for n in range(x.shape[1]) if n not in js]]
            n=collision(y)
            if best is None or n<best[0]:best=n,y,(relax,thumb,radial,ulnar)
            if n==0:break
        x[f]=best[1];settings.append(dict(parameters=best[2],remaining=best[0]))
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg.update(transition=settings,worker_sha256=sha(d/'worker.npz'));(d/'config.json').write_text(json.dumps(cfg));print(k,settings,flush=True)
if __name__=='__main__':
    for k in jobs:fix(k)
