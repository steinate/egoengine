"""Route the hand around the exposed edge before closing, avoiding both the slice and its rack."""
from sandwich_smooth import *
from scipy.optimize import minimize
def approach(x):
    params={}
    for j,e in enumerate(row['events']):
        s=e['side'];a=e['start'];sk=skins[s];u=jids(s)[0];g=fk(x,parents,world);ii=np.arange(a-70,a+1);P=whole_skin(g[ii],sk)
        shoulder=g[ii,u,:3,3];ff=fields[j];fixture=Field(A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/('bread_shelf_0' if s=='L' else 'cheese_plate_0')/'field.npz')
        # Sweep the whole hand, then taper the offset to zero at the first fully seated frame.
        rise=ease(np.arange(len(ii))/26);fall=ease((70-np.arange(len(ii)))/23);profile=rise*fall
        hold=read(out/'analysis.json')['contacts'][j]['hand_depth_max_mm']
        sample=np.arange(len(ii))[::2];vertices=np.unique(np.r_[np.arange(0,P.shape[1],3),np.concatenate(sk.tip)[::2]])
        pts=P[sample][:,vertices]-shoulder[sample,None];idx=ii[sample]
        def score(q):
            rot=mats(profile[sample,None]*q);v=pts@tr(rot)+shoulder[sample,None];d=ff.query(v,idx).min(1)*1000;sup=fixture.query(v,idx).min(1)*1000
            depth=np.maximum(0,-d-.7-(1-fall[sample])*1.4);edge=np.maximum(0,.4-sup)
            return np.mean(depth**2)+2*depth.max()**2+np.mean(edge**2)+2*edge.max()**2+.16*(np.linalg.norm(q)/.1)**2
        rng=np.random.default_rng(918+j)
        seeds=np.r_[np.zeros((1,3)),rng.uniform(-.26,.26,(140,3))]
        best=min(seeds,key=score)
        res=minimize(score,best,method='Nelder-Mead',options=dict(maxiter=115,xatol=.0002));q=res.x
        # Recheck the sparse search on every frame and vertex; add the worst vertices
        # to the working set so a narrow rack lip cannot fall between samples.
        for _ in range(3):
            rr=mats(profile[:,None]*q);full=(P-shoulder[:,None])@tr(rr)+shoulder[:,None]
            da=ff.query(full,ii);db=fixture.query(full,ii)
            vertices=np.unique(np.r_[vertices,da.argmin(1),db.argmin(1)])
            sample=np.arange(len(ii));pts=P[:,vertices]-shoulder[:,None];idx=ii
            q=minimize(score,q,method='Nelder-Mead',options=dict(maxiter=80,xatol=.0002)).x
        x[ii,u,:3,:3]=tr(g[ii,parents[u],:3,:3])@mats(profile[:,None]*q)@g[ii,u,:3,:3]
        params[s]=q.tolist();print(s,'approach',score(np.zeros(3)),score(q),q,flush=True)
    (out/'approach.json').write_text(json.dumps(params));return x
if __name__=='__main__':audit_save(approach(refine_path(follow_patches(),4)))
