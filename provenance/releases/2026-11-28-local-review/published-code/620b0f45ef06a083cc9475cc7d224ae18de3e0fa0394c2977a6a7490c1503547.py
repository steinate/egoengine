"""Retarget the contact patch as one unit through the recorded pour, with continuous arm posture."""
from kettle_wrap import *
import native_audit

def bake(c,grip):
    z=c.z;x=z['local'].astype(float);base=x.copy();W=z['world_transform']
    G=fk(x,parents,W);N=len(x);f=np.arange(N);s=c.s;a,b=c.a,c.b
    u,h,w=jids(s);root=int(np.flatnonzero(parents<0)[0]);ids=c.ids
    # Carry the source approach and withdrawal relative to the contact and release poses.
    P=c.O@grip['M'];cl=np.clip(f,a,b-1);edge=np.linalg.inv(G[cl,w])@G[:,w]
    # Keep a moving handle reference through the last contact; opening precedes translation.
    distance=np.maximum(np.maximum(a-f,0),f-b+1)
    departure=ease((distance-4)/21)
    edge[:,:3,:3]=qslerp(np.broadcast_to(np.eye(3),(N,3,3)),edge[:,:3,:3],departure[:,None])
    edge[:,:3,3]*=departure[:,None]
    target=P@edge
    blend=ease((f-a+56)/56)*ease((b+34-f)/35)
    qr=qslerp(G[:,w,:3,:3],target[:,:3,:3],blend[:,None]);pos=G[:,w,:3,3]+blend[:,None]*(target[:,:3,3]-G[:,w,:3,3])
    close=ease((f-a+35)/35)*ease((b+34-f)/35)
    x[:,ids,:3,:3]=qslerp(x[:,ids,:3,:3],grip['shape'],close[:,None,None,None])
    if hasattr(c, 'approach_path'):
        pos,qr,blend,x[:,ids,:3,:3]=c.approach_path(base,G,grip)
    # Choose local elbow bend, forearm roll and two wrist angles by minimizing shoulder displacement.
    # The active wrist orientation and its material point remain the pose constraints.
    ang=relative_angles(tr(rest[w,:3,:3])@x[:,w,:3,:3]);bend=deg(np.arccos(np.clip((unit(G[:,h,:3,3]-G[:,u,:3,3])*unit(G[:,w,:3,3]-G[:,h,:3,3])).sum(1),-1,1)))
    roll=neutral_forearm(G,(u,h,w),s);lo=np.deg2rad(np.array([30.15,-49.85,-29.85,-14.85])-np.c_[bend,roll,ang[:,:2]])
    hi=np.deg2rad(np.array([129.85,49.85,29.85,14.85])-np.c_[bend,roll,ang[:,:2]])
    axis=unit(rest[w,:3,3]);b0=rest[h,:3,:3]
    def config(v):
        db,dt,df,dd=v.T;el=b0@axisrot([1,0,0],db)@b0.T@base[:,h,:3,:3]@axisrot(axis,dt)
        flex,dev,tw=np.deg2rad(ang).T;flex=flex+df;dev=dev+dd
        aim=np.stack([-np.sin(flex)*np.cos(dev),np.cos(flex)*np.cos(dev),np.sin(dev)],1)
        cr=np.cross([0.,1.,0.],aim);wr=rest[w,:3,:3]@axisrot(unit(cr),np.arctan2(np.linalg.norm(cr,axis=1),aim[:,1]))@axisrot([0,1,0],tw)
        U=qr@tr(wr)@tr(el);E=pos-mv(U@el,rest[w,:3,3]);Sh=E-mv(U,rest[h,:3,3])
        return el,wr,U,E,Sh
    def residual(v):
        _,_,_,E,Sh=config(v);return np.c_[Sh-G[:,u,:3,3],float(os.getenv('KETTLE_ELBOW_WEIGHT','.45'))*(E-G[:,h,:3,3]),.03*v]
    v=np.zeros((N,4))
    for _ in range(22):
        err=residual(v);J=np.stack([(residual(v+.0004*ax)-err)/.0004 for ax in np.eye(4)],axis=2)
        d=np.linalg.solve(tr(J)@J+.00009*np.eye(4),-tr(J)@err[:,:,None])[:,:,0]
        v=np.clip(v+np.clip(d,-.08,.08),lo,hi)
    v=smooth(v,7,axis=0,mode='nearest')
    v=np.clip(v,lo,hi)*blend[:,None]
    el,wr,U,_,_=config(v)
    for jj,rot in [(u,tr(G[:,parents[u],:3,:3])@U),(h,el),(w,wr)]:
        x[:,jj,:3,:3]=signsafe(qslerp(base[:,jj,:3,:3],rot,np.minimum(1,blend*3)[:,None]),float(os.getenv('KETTLE_SIGMA','3')))
    g=fk(x,parents,W)
    # Smooth around the handle axis instead of the wrist centre, avoiding slip when the vessel tips.
    pivot=grip['M'][:3,:3].T@(c.center*.001-grip['M'][:3,3])
    delta=pos+mv(qr,pivot)-g[:,w,:3,3]-mv(g[:,w,:3,:3],pivot)
    shift=delta*blend[:,None]
    # A slow torso weight shift supplies the low-frequency displacement. The clavicle carries
    # the sub-millimetre residual, avoiding a phase delay when the kettle is tilted.
    slow_shift=smooth(shift,1.6,axis=0,mode='nearest')
    x[:,root,:3,3]+=slow_shift@W[:3,:3]
    clav=parents[u];residual=clipped(shift-slow_shift,.005)
    x[:,clav,:3,3]+=mv(tr(G[:,parents[clav],:3,:3]),residual)
    return x

def metrics(c,x,full=False):
    W=c.z['world_transform'];g=fk(x,parents,W);s=c.s
    m=motion(g,x);outcomes={};n=len(x)
    for k in 'LR':
        lm,bad=limits(x,g,k);ids0=[*jids(k),*finger_bones(k).ravel()]
        speed={names[j]:round(peakrot(x[:,j,:3,:3]),3) for j in ids0}
        outcomes[k]=dict(joints=lm,bad=int(bad.sum()),cross=int(np.count_nonzero(hits_all(g,skins[k]))),peak_steps=speed,**m[k])
    ii=np.arange(c.a,c.b,1 if full else 17)
    sites=np.array([c.local_mm(g[i],i) for i in ii]);vec=np.array([c.stat(v) for v in sites])
    grip_centers=np.stack([sites[:,gp].mean(1) for gp in c.groups],1)
    palm,inner,digits,thumb,depth=vec.T
    return outcomes,dict(frames=len(ii),outer_palm_median_mm2=round(float(np.median(palm)),2),outer_palm_p05_mm2=round(float(np.percentile(palm,5)),2),inner_pads_median_mm2=round(float(np.median(inner)),2),palm_inner_frames=int(((palm>=15)&(digits>=2)).sum()),inner_three_frames=int((digits>=3).sum()),thumb_frames=int(thumb.sum()),max_depth_mm=round(float(depth.max()),2),slip_p95_mm=round(float(np.percentile(np.linalg.norm(grip_centers-grip_centers[:1],axis=2),95)),2))
def solve(c):
    for q in sorted(c.out.glob('fit-*.npz')):
        x=bake(c,np.load(q));after,contact=metrics(c,x);s=c.s
        print(q.name,contact,[(k,e['bad'],e['cross'],e['joints']['肘横移']['max'],max(e['peak_steps'].values()),e['peak_steps'][k+'_Hand'],e['wrist_speed_peak_mm_frame'],e['wrist_accel_peak_mm_frame2']) for k,e in after.items()],flush=True)
        np.savez_compressed(c.out/(q.stem+'-worker.npz'),**dict(c.z,local=x.astype(c.z['local'].dtype)))
if __name__=='__main__':solve(Kettle(sys.argv[1]))
