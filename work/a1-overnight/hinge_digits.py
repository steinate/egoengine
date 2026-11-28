"""Keep load-bearing pads in place while moving an intersecting adjacent digit out of their sweep."""
from hinge_impedance import *
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from grade import limits
V='overnight_hinge_digits'
def fit(k):
    parent='overnight_hinge_impedance';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);e,truth,S,c,Q,sur,w,err=geometry(k);s=e['side'][0].upper();sk=skins[s];n=len(x);old=read(folder/parent/(k+'.json'))['cross'][s];pairs={p for f,ii in old for p in ii}
    if not pairs:return
    print(k,pairs,flush=True);ids=sorted(set(i for p in pairs for i in map(int,p)));mask=np.zeros(n);mask[[r[0] for r in old]]=1;mask=gaussian_filter1d(maximum_filter1d(mask,19),2.,mode='nearest');ts=np.unique(np.r_[np.linspace(0,n-1,14,dtype=int),np.array([r[0] for r in old])[::7]]);ds=np.concatenate([sk.tip[j][::3] for j in range(5)]);tar=target_for(Geometry(run,dict(specs[k]['input'],key=k)),e,z);srccloud=np.stack([sk.points(g)[ds] for g in G[ts]]);seeds=[]
    for digit in ids:
        ix=[names.index(s+'_'+DIGITS[digit]+str(i)) for i in (1,2,3)];drv=qmc.Sobol(4,scramble=True,seed=845).random_base2(8)*2-1
        for par in drv*np.array([.24,.25,.34,.27]):
            rv=np.zeros((3,3));rv[0]=par[:3];rv[1:,2]=par[-1]*np.array([1,.75]);y=x[ts].copy();y[:,ix,:3,:3]=y[:,ix,:3,:3]@R.from_rotvec((mask[ts,None,None]*rv).reshape(-1,3)).as_matrix().reshape(len(ts),3,3,3);gs=fk(y,prior['parents'],z['world_transform']);nfail=0;inside=0.;move=0
            for ii,(f,g) in enumerate(zip(ts,gs)):
                P=sk.points(g);nfail+=len(crossings(P,sk,g,s));active=e['start']<=f<e['end_exclusive']
                if active:
                    T,M=tar(f);p=P[sk.digit[digit][::2]]*.001@M[:3,:3].T+M[:3,3];inside=max(inside,-1000*T.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy().min());move=max(move,np.linalg.norm(P[ds]-srccloud[ii],axis=1).max())
            seeds.append((nfail*50+12*max(0,inside-2.7)+.15*move,digit,ix,rv))
    scored=[]
    for _,digit,ix,rv in sorted(seeds,key=lambda r:r[0])[:18]:
        y=x.copy();y[:,ix,:3,:3]=y[:,ix,:3,:3]@R.from_rotvec((mask[:,None,None]*rv).reshape(-1,3)).as_matrix().reshape(n,3,3,3);gs=fk(y,prior['parents'],z['world_transform']);cross=sum(len(crossings(sk.points(g),sk,g,s)) for g in gs)
        # Deduplicate work when the correction affects no load-bearing finger.
        pp=np.stack([sk.points(g)[np.stack([pad[np.linspace(0,len(pad)-1,36,dtype=int)] for pad in sk.tip])]*.001 for g in gs]);P=((pp@S[:,None,:3,:3].transpose(0,1,3,2)+S[:,None,None,:3,3])-c)@Q
        fields=[np.ascontiguousarray(f.values,dtype=float) for f in sur];lat,up=sur[0].grid;h=np.zeros(n);hit=np.zeros(n-1);pk=np.zeros(1);fast(np.ascontiguousarray(P,dtype=float),n,5,36,*fields,*fields[0].shape,np.array([lat[0],up[0],1/np.diff(lat).mean(),1/np.diff(up).mean()]),w,.35,.012,h,hit,pk);rms=np.rad2deg(np.mean((h-truth)**2)**.5);pre=np.rad2deg(abs(h[:e['start']+1]-truth[:e['start']+1]).max());cov=hit[abs(np.diff(truth))>np.deg2rad(.1)].mean()
        scored.append((cross*200+4*rms+5*pre+80*max(0,.9-cov)+np.linalg.norm(rv),digit,rv,y))
    score,digit,rv,y=min(scored,key=lambda v:v[0]);out=folder/V/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));(out/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),digit=DIGITS[digit],local_rotvec=rv.tolist(),blend=mask.tolist())))
    evaluate(k,V);assess((V,k));audit(k,V);check(k,V);print(k,summarize(k,V)['geometry_reasons'],measure(k,V),flush=True)
if __name__=='__main__':fit('close_the_microwave_left_arm')
