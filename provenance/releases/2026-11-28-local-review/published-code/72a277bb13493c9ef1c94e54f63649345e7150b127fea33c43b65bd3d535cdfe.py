"""Guarantee table clearance around an invariant cloth pinch, retiming only free arm travel."""
from cloth_sampling import *
from scipy.ndimage import maximum_filter1d
def finish(c,x):
    x=x.astype(float);f=c.f
    for s in 'LR':
        u,e,w=jids(s);ids=finger_bones(s);js=[u,e,w,*ids.ravel()]
        # Redistribution only within intervals in which the original gripper is open.
        events=[ev for ev in c.row['events'] if ev['side']==s]
        for a,b in zip([0,*[ev['end_exclusive'] for ev in events]],[*[ev['start'] for ev in events],len(x)-1]):
            if b-a<12:continue
            q=x[a:b+1];g=fk(q,parents,c.W);axis=unit(g[:,jids('R')[0],:3,3]-g[:,jids('L')[0],:3,3]);delta=np.abs(np.diff(((g[:,e,:3,3]-g[:,names.index('Spine02'),:3,3])*axis).sum(1)))*1000
            if delta.max()<7.8:continue
            # Keep original boundaries and progressively allocate more time to fast segments.
            density=1+np.maximum(0,smooth(delta,2)/5.4-0.7)*2.8;clock=np.r_[0,np.cumsum(density)];clock*=float(b-a)/clock[-1]
            t=np.interp(np.arange(b-a+1),clock,np.arange(b-a+1));i=np.minimum(t.astype(int),len(q)-2)
            x[a:b+1,js,:3,:3]=qslerp(q[i][:,js,:3,:3],q[i+1][:,js,:3,:3],(t-i)[:,None,None])
        x=apply(x,s,read(c.o/('spider-'+s+'.json'))['selected']['u'])
        # Millimetric changes in the wrist orient the other fingers clear of the table.
        # The clavicle compensates the tiny shift of the pinch midpoint, with no pelvis motion.
        sk=skins[s];vi=c.hand[s]['vertices'];cl=names.index(s+'_Clavicle')
        for rep in range(10):
            G=fk(x,parents,c.W);V=whole_skin(G,sk);mid=V[:,vi].mean(1);h=np.where(V[:,:,0]>.397,V[:,:,2]-c.top,1.)
            idx=h.argmin(1);height=h[f,idx];depth=np.clip(.00018-height,0,.005)
            if depth.max()<.000035:break
            grad=np.cross(V[f,idx]-mid,[0.,0.,1.]);d=grad*depth[:,None]/np.maximum((grad*grad).sum(1),.000055)[:,None]
            d=smooth(clipped(d,.047),1.9,axis=0,mode='nearest');Q=mats(d)
            x[:,w,:3,:3]=tr(G[:,parents[w],:3,:3])@Q@G[:,w,:3,:3]
            diff=mid-G[:,w,:3,3];shift=diff-mv(Q,diff)
            x[:,cl,:3,3]+=mv(tr(G[:,parents[cl],:3,:3]),shift)
    return x
if __name__=='__main__':
 c=Fold(sys.argv[1]);x=finish(c,np.load(c.o/'worker.npz')['local']).astype(c.old.dtype)
 q,e,pel=assess(c,x);summary(q,e,pel);g=fk(x,parents,c.W);print('paired',np.where(paired(g))[0][:80],flush=True)
 np.savez_compressed(c.o/'final.npz',**dict(c.z,local=x))
