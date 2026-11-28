"""Shape the native Worker thumb and index around a thin material edge in hand coordinates."""
from sequence_contact import *
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
sys.path.append(str(here.parent/'a1-conveyor-grip'))
from geometry import pad_geometry
ROOT=dest/'fold-review'
def geometry(s):
    sk=skins[s];ids=finger_bones(s);w=jids(s)[2];g=fk(rest[None],parents,np.eye(4))[0];station=np.linalg.inv(g[w])@g
    _,pads,area=pad_geometry(rig,sk,A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),s)
    def pose(t):
        loc=rest.copy();th=ids[0];loc[th,:3,:3]=rest[th,:3,:3]@mats(clipped(t[:9].reshape(3,3),np.deg2rad([60,50,58])[:,None]))
        ang=np.array([t[9:12],[36,43,26],[39,48,29],[42,51,31]])
        Q=axisrot([0,0,1 if s=='R' else -1],np.deg2rad(ang))
        Q[:,0]=axisrot([1,0,0],np.deg2rad(t[12:16]))@Q[:,0];loc[ids[1:],:3,:3]=rest[ids[1:],:3,:3]@Q
        b=station.copy()
        for j in ids.ravel():b[j]=b[parents[j]]@loc[j]
        return sk.points(b),loc[ids,:3,:3],b
    return sk,ids,pads,pose
def build(s):
    sk,ids,pads,pose=geometry(s)
    previous=np.load(dest/'pick_ham_sandwich_on_conveyor/slice-pinch'/(s+'.npz'))['shape']
    th=ids[0];base=np.r_[matrot(tr(rest[th,:3,:3])@previous[0]).ravel(),[35,50,25],[-3.,0,3,6]]
    p0,p1=pads[:2];rng=np.random.default_rng(191);best=None
    starts=[base]+[base+rng.normal(size=16)*np.r_[[.32]*9,[13]*3,[3]*4] for _ in range(15)]
    lo=np.r_[[-1.1]*9,[10,18,5],[-9]*4];hi=np.r_[[1.1]*9,[62,70,50],[9]*4]
    for start in starts:
        t=np.clip(start,lo+.001,hi-.001)
        def residual(t):
            v,_,_=pose(t);gap=cdist(v[p0],v[p1]);i,j=np.unravel_index(gap.argmin(),gap.shape);direction=unit(v[p0[i]]-v[p1[j]])
            pa=v[p0].mean(0)-v[sk.tip[0]].mean(0);pb=v[p1].mean(0)-v[sk.tip[1]].mean(0)
            # Fit several flesh points on each side, plus keep the other three fingers separate.
            nearest=np.sort(gap.min(0))[:5];restgap=np.array([cdist(v[sk.digit[i][::3]],v[sk.digit[j][::3]]).min() for i in range(5) for j in range(i+1,5) if (i,j)!=(0,1)])
            return np.r_[3*(gap.min()-2.9),nearest-3.7,np.minimum(restgap-1.8,0)*2,max(0,unit(pa)@direction+.18)*3,max(0,-unit(pb)@direction+.18)*3,(t[:9]-base[:9])*.65,(t[9:12]-[35,50,25])*.035,t[12:]*.035]
        rr=least_squares(residual,t,bounds=(lo,hi),max_nfev=65,ftol=5e-5,diff_step=.0003)
        v,sh,b=pose(rr.x);gap=cdist(v[p0],v[p1]);i,j=np.unravel_index(gap.argmin(),gap.shape);pair=[p0[i],p1[j]];hit=hits_all(b[None],sk)[0]
        score=abs(gap[i,j]-2.9)+100*bool(hit)+rr.cost*.08
        if best is None or score<best[0]:
            best=(score,dict(shape=sh,vertices=pair,local_mid=v[pair].mean(0)*.001,gap_mm=gap[i,j],direction=unit(v[pair[0]]-v[pair[1]]),parameters=rr.x,cross=int(hit)))
            if score<.65 and not hit:break
    print(s,best[0],best[1]['gap_mm'],best[1]['cross'],flush=True)
    assert best[1]['cross']==0 and 1.7<best[1]['gap_mm']<4.4
    np.savez_compressed(ROOT/('pinch-'+s+'.npz'),**best[1])
if __name__=='__main__':build(sys.argv[1])
