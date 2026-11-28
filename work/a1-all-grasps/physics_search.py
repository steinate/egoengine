"""Sample opposed fingertip preload in the passive rig to identify viable contact forces.

The best proxy trial is recorded separately. It requires native skeleton fitting
and a fresh full-trajectory replay before it can be reported as a Worker success.
"""
from passive_local import *
def sample(job):
    p,compression=job;z=dict(np.load(p));info=json.loads(p.with_name('meta.json').read_text())
    bones=[k[8:] for k in z if k.startswith('after_g_')]
    thumb=[b for b in bones if 'Thumb3' in b][0];other=[b for b in bones if 'Index3' in b][0]
    t=z['after_pos_'+thumb];q=z['after_pos_'+other];u=q-t;u/=np.maximum(1e-9,np.linalg.norm(u,axis=1,keepdims=True))
    f=np.arange(len(q));a=int(z['b']);b=int(z['e']);w=(np.clip((f-a+18)/18,0,1)*np.clip((b+15-f)/15,0,1))[:,None]
    for bone in bones:
        if bone.endswith('Hand'):continue
        depth=int(bone[-1])/3;direction=1 if 'Thumb' in bone else -1
        z['after_pos_'+bone]=z['after_pos_'+bone]+direction*depth*compression*.001*u*w
    result=module.simulate(z,mechanism=info['mechanism'])
    return dict(key=info['key'],proxy_preload_mm=compression,**result)
if __name__=='__main__':
    dest=Path(sys.argv[1]);jobs=[(p,m) for p in dest.glob('*/probe.npz') for m in (1.5,3.0,5.0)]
    with ProcessPoolExecutor(5) as pool:results=list(pool.map(sample,jobs))
    (dest/'preload-search.json').write_text(json.dumps(results,indent=2))
