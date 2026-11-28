"""Maintain the loaded wrist pose in the material frame while setting the kettle down."""
import sys
tasks=[a for a in sys.argv[1:] if a.startswith('pour_water')]
from bake import *
for k in tasks:
    c=context(k);d=folder/v/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'];s=c['s'];sk=c['sk'];g=fk(x,prior['parents'],z['world_transform']);e=c['ev']['end_exclusive'];wr=c['wr'];T=c['T'];test=target_for(Geometry(run,dict(specs[k]['input'],key=k)),c['ev'],z)
    fr=np.arange(e-24,e+12);weight=ease((fr-e+24)/12)*ease((e+11-fr)/11);W=g[fr,wr];best=None
    for anchor in [e-12,e-20,e-26,e-35,e-42,e-80,c['b']+20,(e+c['b'])//2]:
        target=T[fr]@np.linalg.solve(T[anchor],g[anchor,wr]);change=target.copy();rr=np.linalg.solve(W,target)
        # Continue the terminal positional correction while the fingers withdraw.
        rr[fr>=e]=rr[fr==e-1][0];target=W@rr
        for shift in [np.zeros(3),*[d*mag for mag in [.00035,.0008,.0015,.0022] for d in np.r_[np.eye(3),-np.eye(3)]]]:
            change[:,:3,3]=W[:,:3,3]+(target[:,:3,3]+shift-W[:,:3,3])*weight[:,None];change[:,:3,:3]=mix(W[:,:3,:3],target[:,:3,:3],weight)
            y=x[fr].copy();realize(y,g[fr],s,change);newg=fk(y,prior['parents'],z['world_transform'])
            if all(contact(sk.points(m),sk,*test(f),'opposition')[0] for f,m in zip(fr[fr<e][::-1],newg[fr<e][::-1])) and all(not crossings(sk.points(m),sk,m,s) for m in newg):
                best=(anchor,shift.tolist(),y);break
        if best:break
    assert best is not None
    x[fr]=best[2];cfg['settle_wrist']=dict(reference_frame=best[0],delta_m=best[1],interval=fr[[0,-1]].tolist());np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg['worker_sha256']=sha(d/'worker.npz');(d/'config.json').write_text(json.dumps(cfg));print(k,cfg['settle_wrist'],flush=True)
