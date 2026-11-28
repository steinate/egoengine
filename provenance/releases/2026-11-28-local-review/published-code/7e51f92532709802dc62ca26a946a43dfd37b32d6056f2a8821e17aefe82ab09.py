"""Unwind the authored neck bend and lower released arms to the sides of the table."""
from cloth_verify import *
def settle(c,x):
 x=x.astype(float);n=len(x);f=np.arange(n)
 for name in ('NeckTwist01','NeckTwist02','Head'):
    j=names.index(name);x[:,j,:3,:3]=rest[j,:3,:3]
 for s in 'LR':
    u,e,w=jids(s);ds=finger_bones(s);side=1 if s=='L' else -1;g=fk(x,parents,c.W)
    start=max(ev['end_exclusive'] for ev in c.row['events'] if ev['side']==s)+75
    if start>=n-60:continue
    q=slice(start,n);G=g[q];S=G[:,u,:3,3];H=G[:,w,:3,3];E=G[:,e,:3,3]
    a=ease((f[q]-start)/75);b=ease((f[q]-start-70)/75)
    end=np.tile([.244,S[0,1]+side*.166,S[0,2]-.414],(len(a),1))
    raised=end.copy();raised[:,0]=.283;raised[:,2]=H[:,2]+.027;raised[:,1]+=side*.074
    target=H*(1-a[:,None])+raised*a[:,None]+(end-raised)*b[:,None]
    target[:,1]+=side*.086*np.sin(np.pi*a)
    l1,l2=[np.linalg.norm(rest[j,:3,3]) for j in (e,w)];max_reach=np.sqrt(l1*l1+l2*l2+2*l1*l2*np.cos(np.deg2rad(36)))
    target=S+clipped(target-S,max_reach)
    pole=unit(unit(E-S)*(1-a[:,None])+unit(np.array([-.7,.64*side,-.24]))*a[:,None]);U,ER,_,_,_,tw,_,_=arm(S,target,G[:,w,:3,:3],pole,s,[u,e,w])
    # Reuse the original forearm roll at the joining frame and slowly approach neutral.
    roll=neutral_forearm(g[start:start+1],[u,e,w],s)[0];ER=ER@axisrot(unit(rest[w,:3,3]),np.deg2rad(roll*(1-a)-tw))
    x[q,u,:3,:3]=tr(G[:,parents[u],:3,:3])@U;x[q,e,:3,:3]=tr(U)@ER
    x[q,w,:3,:3]=qslerp(x[q,w,:3,:3],rest[w,:3,:3],a[:,None])
    # Maintain the collision-tested loose hand until the elbow settles.
 # Clear the inside of the jacket during the shirt's initial reach.
 if c.k=='fold_short_shirts':
    j=jids('L')[0];G=fk(x,parents,c.W);t=ease((75-f)/26)
    Q=axisrot([0,0,1],np.deg2rad(-11.)*t)
    x[:,j,:3,:3]=tr(G[:,parents[j],:3,:3])@Q@G[:,j,:3,:3]
 return x.astype(c.old.dtype)
if __name__=='__main__':
 c=Fold(sys.argv[1]);z=dict(np.load(c.o/'before-neck.npz'));x=settle(c,z['local']);v,e,h=assess(c,x);summary(v,e,h)
 np.savez_compressed(c.o/'posture.npz',**dict(z,local=x))
