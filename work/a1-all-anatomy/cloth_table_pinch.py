"""Choose native pad contacts exposed at a tabletop, then test all ten digit pairs."""
from cloth_pinch import *
def fit(s):
    sk,ids,pads,original=geometry(s);hand=dict(np.load(ROOT/('pinch-'+s+'.npz')));base=hand['parameters'];g=fk(rest[None],parents,np.eye(4))[0];w=jids(s)[-1];b0=np.linalg.inv(g[w])@g;th=ids[0]
    # Heights in the native wrist frame from a range of horizontal approaches.
    sg=1 if s=='R' else -1
    up=unit(np.array([[sg*.85,-.52,.0],[sg*.94,-.28,-.12],[sg*.79,-.58,.16]]))
    def pose(t):
        loc=rest.copy();loc[th,:3,:3]=rest[th,:3,:3]@mats(clipped(t[:9].reshape(3,3),np.deg2rad([60,50,58])[:,None]))
        angles=np.array([t[9:12],t[16:19],t[16:19]+[3,2,2],t[16:19]+[6,5,4]])
        Q=axisrot([0,0,1 if s=='R' else -1],np.deg2rad(angles));Q[:,0]=axisrot([1,0,0],np.deg2rad(t[12:16]))@Q[:,0]
        loc[ids[1:],:3,:3]=rest[ids[1:],:3,:3]@Q;b=b0.copy()
        for j in ids.ravel():b[j]=b[parents[j]]@loc[j]
        return sk.points(b),loc[ids,:3,:3],b
    p0,p1=pads[:2];rng=np.random.default_rng(131);best=None;sample=np.unique(np.r_[np.arange(0,len(sk.coef),5),*sk.tip])
    def parts(t):
        v,sh,b=pose(t);dist=cdist(v[p0],v[p1]);i,j=np.unravel_index(dist.argmin(),dist.shape);ix=[p0[i],p1[j]];mid=v[ix].mean(0);height=(v[sample]-mid)@up.T
        return v,sh,b,dist,ix,height
    for j in range(30):
        start=np.r_[base,[53,70,49]] if j==0 or j%6==0 else start+rng.normal(size=19)*np.r_[[.20]*9,[10]*3,[3]*4,[9]*3]
        start=np.clip(start, np.r_[[-1.0]*9,[6,15,6],[-8]*4,[12,17,9]],np.r_[[1.0]*9,[59,68,50],[8]*4,[63,72,55]])
        v0=pose(start)[0];dist=cdist(v0[p0],v0[p1]);mid_height=((v0[p0]@up.T).mean(1)[:,None]+(v0[p1]@up.T).mean(1)[None,:])/2
        ij=np.unravel_index((dist*.60+mid_height).argmin(),dist.shape);pair=[p0[ij[0]],p1[ij[1]]]
        lo=np.r_[[-1.1]*9,[5,14,5],[-9]*4,[8,13,6]];hi=np.r_[[1.1]*9,[60,69,51],[9]*4,[64,73,56]]
        def fun(t):
            v,sh,b,ds,ix,h=parts(t);near=np.array([cdist(v[sk.digit[i][::4]],v[sk.digit[j][::4]]).min() for i in range(5) for j in range(i+1,5) if (i,j)!=(0,1)])
            mid=v[pair].mean(0);h=(v[sample]-mid)@up.T;d=v[pair[0]]-v[pair[1]]
            return np.r_[5*(np.linalg.norm(d)-2.8),4*min(0,ds.min()-2.6),np.minimum(0,h.min(0)+2.5)*2.4,np.minimum(near-2.,0)*3.,(t[:9]-base[:9])*.75,(t[9:12]-[32,48,24])*.032,t[12:16]*.045,(t[16:19]-[35,38,24])*.023]
        step=np.r_[[.0006]*9,[.025]*10];jac=lambda t:np.column_stack([(fun(t+a)-initial)/step[i] for initial in [fun(t)] for i,a in enumerate(np.diag(step))])
        res=least_squares(fun,np.clip(start,lo+.01,hi-.01),bounds=(lo,hi),max_nfev=90,jac=jac,ftol=1e-5);v,sh,b,ds,ix,h=parts(res.x);ix=pair;gap=np.linalg.norm(v[ix[0]]-v[ix[1]]);h=(v[sample]-v[ix].mean(0))@up.T;hit=hits_all(b[None],sk)[0];score=res.cost+1e6*bool(hit)+1e5*(not 1.6<gap<4.4);start=res.x
        if best is None or score<best[0]:
            best=score,res.x,dict(shape=sh,vertices=ix,local_mid=v[ix].mean(0)*.001,gap_mm=gap,direction=unit(v[ix[0]]-v[ix[1]]),parameters=res.x[:16],support_parameters=res.x,cross=int(hit))
        else:start=best[1]
        if not best[-1]['cross'] and 1.6<best[-1]['gap_mm']<4.4:np.savez_compressed(ROOT/('pinch-'+s+'.npz'),**best[-1])
        print(s,j,round(res.cost,1),round(ds.min(),2),h.min(0).round(1),hit,flush=True)
    if best[-1]['cross'] or not 1.6<best[-1]['gap_mm']<4.4:raise ValueError(best[:2])
    np.savez_compressed(ROOT/('pinch-'+s+'.npz'),**best[-1])
if __name__=='__main__':fit(sys.argv[1])
