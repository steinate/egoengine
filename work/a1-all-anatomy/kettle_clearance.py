"""Check all hand skin samples and project a smooth pregrasp/withdrawal path out of the kettle walls."""
from kettle_wrap import *
def clearance(c,x):
    W=c.z['world_transform'];g=fk(x,parents,W);N=len(x);f=np.arange(N);root=int(np.flatnonzero(parents<0)[0]);O=c.O
    pts=np.array([c.local_mm(q,i) for i,q in enumerate(g)])
    dq=np.zeros((N,3));hold=(f>=c.a)&(f<c.b)
    margin=np.where(hold,2.8,1.7)
    for _ in range(46):
        corr=np.zeros_like(dq)
        # The signed field contains both sides of the bar and the main kettle wall.
        for i in np.r_[0:c.a+8,c.b-9:N]:
            p=pts[i]+dq[i];d=c.gap(p);idx=np.argsort(d)[:14]
            err=np.minimum(0,d[idx]+margin[i])
            if err.min()>=-.008:continue
            v=p[idx];J=np.stack([(c.gap(v+e*.45)-c.gap(v-e*.45))/.9 for e in np.eye(3)],1)
            J[err>=0]=0
            corr[i]=np.linalg.solve(J.T@J+.6*np.eye(3),-J.T@err)
        dq+=smooth(clipped(corr,1.8),1.6,axis=0,mode='nearest')*.85
        dq=smooth(dq,.68,axis=0,mode='nearest');dq[hold]=clipped(dq[hold],1.5)
    # Near release the recorded pot can rock over successive frames. A smooth, local
    # displacement avoids the upper bridge even when several wall normals disagree.
    from scipy.optimize import minimize
    rng=np.random.default_rng(871)
    windows=np.r_[0:c.a+8,c.b-9:N]
    for iteration in range(9):
        current=np.array([-c.gap(pts[i]+dq[i]).min() for i in windows])
        fr=windows[current.argmax()]
        if current.max()<3.75:break
        ii=np.arange(max(0,fr-11),min(N,fr+12))
        profile=np.exp(-.5*((ii-fr)/3.0)**2)
        cloud=pts[ii]+dq[ii,None]
        closest=np.stack([np.argsort(c.gap(v))[:55] for v in cloud])
        active=cloud[np.arange(len(ii))[:,None],closest]
        def loss(q):
            pos=active+profile[:,None,None]*q
            dd=c.gap(pos.reshape(-1,3)).reshape(pos.shape[:2])
            bad=np.maximum(0,-dd-2.85);peak=bad.max(1)
            return 3*peak.max()**2+.5*np.sum(peak**2)+.04*np.mean(bad**2)+.013*np.dot(q,q)
        tested=np.r_[np.zeros((1,3)),rng.uniform(-9,9,(160,3))]
        q=min(tested,key=loss)
        result=minimize(loss,q,method='Powell',bounds=[(-14,14)]*3,options={'maxiter':12,'xtol':.02})
        if loss(np.zeros(3))-min(result.fun,loss(q))<.04:break
        dq[ii]+=profile[:,None]*(result.x if result.fun<loss(q) else q)
    world_shift=mv(O[:,:3,:3],dq*.001)
    x[:,root,:3,3]+=world_shift@W[:3,:3]
    return x
