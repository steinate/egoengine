"""Search smooth digit-specific closure timing using collision-free finger poses from the original approach."""
import sys
jobs=sys.argv[1:]
from plan import *
def run_phase(k):
    c=context_for(k);d=folder/V/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'];src=c['z']['local'];flat=c['js'].ravel();s=c['s'];sk=c['sk'];world=z['world_transform'];rng=np.random.default_rng(2718);settings=[]
    for l,r,release in [(c['b']-51,c['b'],False),(c['e']-1,min(len(x)-1,c['e']+42),True)]:
        fr=np.arange(l,r+1);gg=fk(x[fr],prior['parents'],world)
        if all(not crossings(sk.points(m),sk,m,s) for m in gg):continue
        # Move continuously along an already-used, collision-free digit path and
        # introduce the new hold one digit at a time while there is still clearance.
        t0=np.linspace(0,1,len(fr));t0=1-t0 if release else t0
        target=x[r if not release else l,flat,:3,:3];base=src[fr][:,flat,:3,:3];best=len(fr);besty=None
        for trial in range(2300):
            if trial==0:off=np.full(5,.24);duration=np.full(5,.72)
            else:off=rng.uniform(-.12,.75,5);duration=np.clip(rng.uniform(.30,.76,5),.23,1.-off)
            wt=ease((t0[:,None]-off)/duration);ends=ease(t0/.1)[:,None];wt*=ends
            # Optionally advance or delay the entire recorded collision-free pregrasp.
            idx0=fr if trial%3==0 else np.clip(np.rint(fr+(-1 if release else 1)*np.sin(t0*np.pi)*rng.uniform(-15,15)).astype(int),l,r)
            p0=src[idx0][:,flat,:3,:3];q=mix(p0.reshape(-1,3,3),np.broadcast_to(target,p0.shape).reshape(-1,3,3),np.repeat(wt,3,axis=1).ravel()).reshape(p0.shape)
            y=x[fr].copy();y[:,flat,:3,:3]=q;ag=fk(y,prior['parents'],world)
            if any(crossings(sk.points(m),sk,m,s) for m in ag[2:-1:4]):continue
            n=sum(bool(crossings(sk.points(m),sk,m,s)) for m in ag)
            if n<best:best=n;besty=y;setting=dict(interval=[int(l),int(r)],onset=off.tolist(),duration=duration.tolist(),original_frames=idx0.tolist())
            if best==0:break
        print(k,l,r,'remaining',best,flush=True);assert best==0;x[fr]=besty;settings.append(setting)
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg['worker_sha256']=sha(d/'worker.npz');cfg['digit_timing']=settings;(d/'config.json').write_text(json.dumps(cfg))
for k in jobs:run_phase(k)
