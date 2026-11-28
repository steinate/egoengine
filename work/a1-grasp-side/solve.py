from targets import *
from arm import fit
from joints import exp,logrot,measure
from polish import restore
from joint_axes import evaluate
from shoulder import humeral
import hashlib
def smooth(x):
 x=np.clip(x,0,1);return x*x*(3-2*x)
def transf(R,p):
 a=np.eye(4);a[:3,:3]=R;a[:3,3]=p;return a
def basis(x):
 x=x.copy();x[2]=0;x/=np.linalg.norm(x);return np.stack((x,np.cross([0,0,1],x),[0,0,1]),1)
def plan(k,name,side,method):
 m,d,h,g,e,b,end,tri,T,c,u=frames(k,name,side);w=d['world_transform'];l=d['local'];ref=l.copy();times=np.arange(len(l));j=h.idx(side+'_Hand');wrist=g[:,j].copy();hint=ref.copy()
 ramp=smooth((times-max(0,b-85))/max(1,min(62,b-7)))*smooth((end+40-times)/36) if end<len(l) else smooth((times-max(0,b-85))/max(1,min(62,b-7)))
 if method.startswith('mirror'):
    other='L' if side=='R' else 'R';otherkey=k.replace('_right_arm','_left_arm')
    othername=name
    if method=='mirrored_pair':
        otherkey=k
        othername={'pick_object_right1':'pick_object_left1','pick_object_left':'pick_object_right','tooth_paste':'tooth_brush'}[name]
    _,dl,_,gl,_,bl,el,_,TL,cl,ul=frames(otherkey,othername,other)
    ix=np.clip(np.rint(np.interp(times,[0,b,end-1,len(l)],[0,bl,el-1,len(gl)])).astype(int),0,len(gl)-1)
    wr=normal(h,g)[b];wl=normal(h,gl)[bl];mirror=basis(wr)@np.diag([-1.,1,1])@basis(wl).T
    M=transf(mirror,c-mirror@cl)
    restg=h.fk(h.rest[None],np.eye(4))[0];a=restg[h.idx('R_Upperarm'),:3,3]-restg[h.idx('L_Upperarm'),:3,3];a/=np.linalg.norm(a);H=np.eye(3)-2*np.outer(a,a)
    C=None
    for jj,nn in enumerate(h.names):
        if not nn.startswith(side+'_'):continue
        i=h.idx(other+nn[1:]);C1=restg[i,:3,:3].T@H@restg[jj,:3,:3];V=dl['local'][ix,i,:3,:3]
        mapped=h.rest[jj,:3,:3]@C1.T@h.rest[i,:3,:3].T@V@C1
        hint[:,jj,:3,:3]=mapped
        if jj==j:C=C1
        if any(dig in nn for dig in ('Thumb','Index','Mid','Ring','Pinky')):
            old=l[:,jj,:3,:3].copy();l[:,jj,:3,:3]=old@exp(logrot(old.swapaxes(1,2)@mapped)*ramp[:,None])
    # Once contact is established, keep the mirrored grasp in the *right* object's frame.
    target=T@np.linalg.inv(T[b])@M@TL[bl]@np.linalg.inv(TL[ix])@gl[ix,h.idx(other+'_Hand')]@transf(C,np.zeros(3))
 else:
    a=float(method); # Rotate about the original local upright axis, carried with the replay.
    yaw=Rotation.from_euler('z',a,degrees=True).as_matrix()
    M=np.linalg.inv(T[b])@transf(yaw,c-yaw@c)@T[b];target=T@M@np.linalg.inv(T)@wrist
 RT=target[:,:3,:3];U,_,V=np.linalg.svd(RT);target[:,:3,:3]=U@V
 R=wrist[:,:3,:3];target[:,:3,:3]=R@exp(logrot(R.swapaxes(1,2)@target[:,:3,:3])*ramp[:,None]);target[:,:3,3]=wrist[:,:3,3]+(target[:,:3,3]-wrist[:,:3,3])*ramp[:,None]
 target_dir=out/method/'final'/k;target_dir.mkdir(parents=True,exist_ok=True);np.savez_compressed(target_dir/'goal.npz',wrist=target,local_hint=hint,local=l)
 if '--target-only' in sys.argv:return
 fit(h,l,w,side,target,hint)
 # Distant interactions on the same arm retain their original pose.
 active=ramp>0;l[~active]=ref[~active]
 t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s']
 metrics,_=measure(h,l,t);ax=evaluate(h,l)
 restore(h,l,side,{i for i,row in enumerate(metrics) if (row>h.cap[i]+.03).any()}|{h.idx(s) for s,z in ax.items() if z['max_excess_deg']>.08})
 gg=h.fk(l,w);ww,pp=pose(h,gg,side);own=normal(h,gg)*(1 if side=='R' else -1);delta=np.sum((pp-c)*own,axis=1)*1000;dx=(ww[b]-c)@own[b]*1000;metrics,_=measure(h,l,t)
 idx=np.arange(b,end);werr=np.linalg.norm(target[idx,:3,3]-ww[idx],axis=1)*1000
 dest=out/method/'final'/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**d)
 audit=dict(key=k,method=method,at_grasp_mm=float(delta[b]),approach_mm=float(np.median(delta[max(0,b-12):b+3])),wrist_mm=float(dx),limits_ok=bool((metrics<=h.cap+.085).all()),axis_excess=max(x['max_excess_deg'] for x in evaluate(h,l).values()),humerus=float(max(abs(humeral(h,l,s)).max() for s in 'LR')),tracking_p95_mm=float(np.percentile(werr,95)),start=b,end=end)
 write(dest/'side.json',audit);write(dest/'source.json',{**m,'worker':str(src/'final'/k/'worker.npz')})
 print(audit,flush=True)
if __name__=='__main__':plan(*sys.argv[2:6])
