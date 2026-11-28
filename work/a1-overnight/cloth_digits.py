"""Refine individual native digits only around observed failures, keeping the wrist and cloth sequence."""
from qualification import *
from patchaudit import patches
from cloth_material import verify_full
from cloth_relative import audit as relative
from lock import R
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
import os
V='overnight_cloth_digits'
def repair(k):
    parent='overnight_free_reach';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();N=len(x);row=specs[k];geo=Geometry(run,dict(row['input'],key=k));events=row['windows'];log={}
    cap=np.deg2rad(18.)
    for side,sk in skins.items():
        ev=[(e,target_for(geo,e,z)) for e in events if e['side'][0].upper()==side]
        jt=[[names.index(side+'_'+d+str(i)) for i in (1,2,3)] for d in DIGITS];sgn=1 if side=='R' else -1
        opt=np.vstack([[0,0,0,0],np.eye(4),-np.eye(4),np.array([[.6,1.,.4,0],[-.6,1.,.4,0],[.6,-1.,-.4,0],[-.6,-1.,-.4,0],[0,1.,-1.,0],[0,-1.,1.,0]])]);hist=[]
        def context(f):
            for e,t in ev:
                if e['begin']<=f<e['end']:return t(f)
        for it in range(3):
            original=x.copy();G=fk(x,prior['parents'],z['world_transform'])
            failed={};scores=[]
            for f,frame in enumerate(G):
                P=sk.points(frame);pairs=crossings(P,sk,frame,side);cx=context(f);miss=cx is not None and not patches(P,sk,*cx,True)
                if pairs or miss:failed[f]=(pairs,miss)
            if not failed:break
            mask=np.isin(np.arange(N),list(failed));regions=spans(maximum_filter1d(mask.astype(int),9)>0)
            for a,b in regions:
                fbad=np.array([f for f in failed if a<=f<=b],int)
                samples=fbad[np.linspace(0,len(fbad)-1,min(12,len(fbad)),dtype=int)];samples=np.unique(np.r_[a,b,samples]);C=[context(i) for i in samples]
                digits=set(int(d) for f in fbad for pair in failed[f][0] for d in pair)
                if any(failed[f][1] for f in fbad):digits|={0,1,2}
                if not digits:continue
                base=x[samples].copy()
                def metric(local):
                    GG=fk(local,prior['parents'],z['world_transform']);cross=miss=0;reverse=0
                    for f,g,c in zip(samples,GG,C):
                        P=sk.points(g);cross+=len(crossings(P,sk,g,side));ls=np.array([P[ids].mean(0) for ids in sk.tip[1:]])
                        ax=unit(g[jt[4][0],:3,3]-g[jt[1][0],:3,3]);reverse+=max(0.,-1.5-(np.diff(ls,axis=0)@ax).min())
                        if c is not None:miss+=int(not patches(P,sk,*c,True))
                    return 29*cross+33*miss+3*reverse
                cur=metric(base);init=cur;choice={};ts=np.arange(max(0,a-6),min(N,b+7));w=np.minimum(1,np.minimum((ts-a+7)/7,(b+7-ts)/7));w=w*w*(3-2*w)
                for d in sorted(digits,reverse=True):
                    joints=jt[d];best=(cur,None,None)
                    for degrees in (2.,5.,10.,16.):
                        for pattern in opt[1:]:
                            ang=pattern*np.deg2rad(degrees);trial=base.copy();rv=np.array([[ang[0],0,sgn*ang[1]],[0,0,sgn*ang[2]],[0,0,sgn*ang[3]]])
                            trial[:,joints,:3,:3]=base[:,joints,:3,:3]@R.from_rotvec(rv).as_matrix()
                            val=metric(trial)+.08*np.linalg.norm(ang)/cap
                            if val<best[0]:best=val,rv,trial
                    if best[1] is None:continue
                    cur,rv,base=best;choice[d]=rv.tolist();change=R.from_rotvec((w[:,None,None]*rv[None]).reshape(-1,3)).as_matrix().reshape(len(ts),3,3,3)
                    x[ts[:,None],joints,:3,:3]=x[ts[:,None],joints,:3,:3]@change
                hist.append(dict(iteration=it,span=[int(a),int(b)],sample=samples.tolist(),before=init,after=cur,rotations=choice))
            if np.max(abs(x-original))<1e-8:break
        log[side]=hist
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),digits=log)))
    os.environ['A1_CLOTH_VARIANT']=V;verify_full(k,events);evaluate(k,V);assess((V,k));q=summarize(k,V);relative(k);print(k,q['geometry_reasons'],q['miss'],flush=True)
def safe(k):
    try:repair(k)
    except Exception:(HERE/(k+'.clothdigits-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,['fold_towels','fold_short_pants','fold_short_shirts']))
