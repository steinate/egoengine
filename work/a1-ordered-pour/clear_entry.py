"""Choose a smooth collision-free final approach to the fixed held pose on the native exterior."""
import sys
jobs=sys.argv[1:]
from plan import *
from scipy.ndimage import map_coordinates
def clear(k):
    c=context_for(k);d=folder/V/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'];sk=c['sk'];s=c['s'];b=c['b'];fr=np.arange(max(0,b-42),b+1);O=c['O'][fr];h=c['z']['world_transform'];g=fk(x[fr],prior['parents'],h);P=np.stack([material(c,f,sk.points(G)) for f,G in zip(fr,g)]);W=g[:,c['wr']];wgt=np.linspace(0,1,len(fr))
    F=c['F'];cen=F['centers'][abs(F['z']*1000-c['mid']).argmin()]*1000;rad=unit(P[-1,c['palm'],:2].mean(0)-cen);tang=np.array([-rad[1],rad[0]]);tree=c['tree'];T=c['T'][b]
    def sdf(p):
        if 'grid' not in F:
            iz=np.searchsorted(F['z']*1000,p[...,2]).clip(0,len(F['z'])-1);return np.linalg.norm(p[...,:2]-F['centers'][iz]*1000,axis=-1)-1000*F['r'][iz]
        lo=F['lo']*1000;hi=F['hi']*1000;n=np.array(F['grid'].T.shape)-1;q=(p-lo)/(hi-lo)*n;cc=np.clip(q,0,n)
        return map_coordinates(F['grid'].T,cc.reshape(-1,3).T,order=1).reshape(q.shape[:-1])*1000+np.linalg.norm((q-cc)*(hi-lo)/n,axis=-1)
    region=np.unique(np.r_[np.arange(0,len(P[0]),7),np.concatenate(c['pads'])[::4]])
    # Include any deep region in the coarse mesh search.
    pits=sdf(P);region=np.unique(np.r_[region,np.where(pits.min(0)<-2)[0][::2]]);ref=P[::2,region];scores=[]
    for centre in [.54,.68,.79,.84,.90]:
        t=wgt;profile=ease(np.minimum(t/centre,(1-t)/(1-centre)))
        for angle in np.arange(0,2*np.pi,np.pi/8):
            direction=np.cos(angle)*rad+np.sin(angle)*tang
            for xy in [0,14,30,50,78]:
                for dz in [-32,0,25,55,90]:
                    offset=np.r_[direction*xy,dz];shift=profile[:,None]*offset
                    sd=sdf(ref+shift[::2,None,:]);deep=max(0,-sd.min());score=15*max(0,deep-2.2)**2+np.maximum(0,-sd-2).max(1).sum()+.011*np.linalg.norm(offset)
                    scores.append((score,centre,offset.tolist()))
    scores.sort();best=None
    for _,t,offset in scores[:100]:
        target=W.copy();shift=ease(np.minimum(wgt/t,(1-wgt)/(1-t)))[:,None]*offset;target[:,:3,3]+=(O[:,:3,:3]@(shift*.001)[:,:,None]).squeeze(-1)
        y=x[fr].copy();realize(y,g,s,target);ng=fk(y,prior['parents'],h);p=np.stack([material(c,f,sk.points(G)) for f,G in zip(fr,ng)]);depth=-sdf(p).min(1);score=depth.max()+.2*np.sum(np.maximum(0,depth-3.))
        if best is None or score<best[0]:best=score,t,offset,y,float(depth.max())
        if depth.max()<3.:break
    x[fr]=best[3];np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg['worker_sha256']=sha(d/'worker.npz');cfg['approach_clearance']=dict(centre=best[1],waypoint_mm=best[2],interval=[int(fr[0]),b],field_peak_mm=best[4]);(d/'config.json').write_text(json.dumps(cfg));print(k,cfg['approach_clearance'],flush=True)
for k in jobs:clear(k)
