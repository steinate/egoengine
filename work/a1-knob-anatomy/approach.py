"""Evaluate a small, smooth wrist-yaw correction during seating; leave every loaded frame untouched."""
from fit import *
from hashlib import sha256
def produce(s):
    k,src,orig,a,ids=setup(s);dest=B/k;z=dict(np.load(dest/'worker.npz'));base=z['local'];g=fk(base,parents,z['world_transform'])
    u,e,w=ids; f=np.arange(len(base));win=ease((f-a+36)/14)*ease((a-f)/17)
    cfg=json.loads((dest/'config.json').read_text())
    for ang in [0,-4,4,-8,8]:
        x=base.copy();q=axisrot([0.,0,1],np.deg2rad(ang*win))
        x[:,w,:3,:3]=tr(g[:,e,:3,:3])@q@g[:,w,:3,:3];x[a:]=base[a:]
        p=dest/'approaches'/str(ang);p.mkdir(parents=True,exist_ok=True);out=dict(z,local=x)
        np.savez_compressed(p/'worker.npz',**out);m=baseline(s,out,a,ids)
        c=dict(cfg,approach_yaw_deg=ang,worker_sha256=sha256((p/'worker.npz').read_bytes()).hexdigest())
        c['diagnostics']['after']=m;(p/'config.json').write_text(json.dumps(c,indent=2))
if __name__=='__main__':
    for s in 'LR':produce(s)
