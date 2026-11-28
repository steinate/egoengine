"""Fit the pregrasp on an expanded box, leaving both opposing finger pads outside its silhouette."""
from cube_grip import *
def pregrasp(c):
    cf=dict(np.load(c.out/(c.s+'-grip.npz')));seed=cf['parameters'].copy();M=cf['M'];groups=[*c.pads,c.palm];normal=cf['normals']
    v,_,_=c.shape(seed);v=v@M[:3,:3].T+M[:3,3]*1000
    ix=[a[np.argsort(np.linalg.norm(v[a]-tar,axis=1))[:9]] for a,tar in zip(groups,cf['targets'])]
    # Solve the lower finger pads alongside the box before squeezing. Keep the palm above its top.
    desired=[v[q]+n*(10 if i<5 else 8) for i,(q,n) in enumerate(zip(ix,normal))]
    lo=np.r_[[-12]*3,[-.16]*3,[-1.35]*9,[1]*12,[-9.7]*4];hi=np.r_[[12]*3,[.16]*3,[1.35]*9,np.tile([68.,83.,62.],4),[9.7]*4]
    start=seed.copy();start[:6]=0;start[2]=7
    def pose(t):
        v,sh,B=c.shape(t);mat=M.copy();mat[:3,:3]=mats(t[3:6])@mat[:3,:3];mat[:3,3]+=t[:3]*.001;v=v@mat[:3,:3].T+mat[:3,3]*1000;return v,sh,mat,B
    def res(t):
        v,sh,mat,B=pose(t);constraints=[]
        for q,target,n in zip(ix,desired,normal):
            d=v[q]-target;constraints.extend((d@n)*.7);constraints.extend(d.mean(0)*.5)
        h=np.max(abs(v[:,:2])-c.half[:2],axis=1)
        dist=np.maximum(h,v[:,2]-c.half[2]);sep=[min(0,cdist(v[c.sk.digit[i][::4]],v[c.sk.digit[j][::4]]).min()-2) for i in range(5) for j in range(i+1,5)]
        return np.r_[constraints,np.minimum(np.sort(dist)[:18]-3,0)*2.,np.minimum(v[:,2].min()+c.half[2]-1.3,0)*3,sep,(t[6:15]-seed[6:15])*2,(t[15:]-seed[15:])*.045,t[:3]*.07,t[3:6]*2.]
    rr=least_squares(res,np.clip(start,lo+.001,hi-.001),bounds=(lo,hi),max_nfev=70,diff_step=.0006)
    v,sh,mat,B=pose(rr.x);print(c.key,c.s,'open',hits_all(B[None],c.sk)[0],np.minimum(np.max(abs(v[:,:2])-c.half[:2],axis=1),100).min(),flush=True)
    np.savez_compressed(c.out/(c.s+'-open.npz'),M=mat,shape=sh,params=rr.x)
if __name__=='__main__':pregrasp(Cube(sys.argv[1],sys.argv[2]))
