"""Register native Worker wrap examples to the new affordance and rank bounded wrist IK seeds."""
from feature import *
from refit import ArmSkin,Human,run,src,Rotation
from side_reach import solve,threadpool_limits
import shutil,contextlib,io
def seed(k):
    name,s,(m,_,h,G,e,b,end,tri,T,c,u)=inputs(k);f=model(k,tri,T,b);center=f['center'];dr=out/'library'/k;dr.mkdir(exist_ok=True,parents=True)
    wine='pour_redwine_'+('right_arm' if s=='R' else 'left_arm');_,ww,h,gw,_,bw,ew,tr,Tw,_,_=frames(wine,'decanter',s)
    if s=='R':ww=dict(np.load(out/'alternate/final'/wine/'worker.npz'));gw=h.fk(ww['local'],ww['world_transform'])
    a=ArmSkin(Human(),s,ww['local'],ww['world_transform']);pts,_=a.vertices();pts=pts.cpu().numpy()
    ids=np.arange(bw,ew);tc=tr@Tw[bw,:3,:3].T+Tw[bw,:3,3];low=tc.min((0,1));high=tc.max((0,1));opts=[]
    for j,t in enumerate([bw+10,(bw+ew)//2,ew-22]):
        mat=Tw[bw]@np.linalg.inv(Tw[t]);P=pts[t]@mat[:3,:3].T+mat[:3,3];z=np.clip(np.median(P[:,2]),low[2]+.50*(high[2]-low[2]),low[2]+.74*(high[2]-low[2]));rr=rings(tc,z);C=np.r_[rr[0][0],z];W=mat@gw[t,h.idx(s+'_Hand')];offset=W[:3,3]-C
        if name=='pot':
            body=rings(tri@T[b,:3,:3].T+T[b,:3,3],center[2])[0][0];outward=center[:2]-body
        else:outward=u[:2].copy()
        outward/=np.linalg.norm(outward);native=offset[:2]/np.linalg.norm(offset[:2])
        for i,delta in enumerate([0,40,-40,80,-80,140,-140]):
            yaw=np.arctan2(*outward[::-1])-np.arctan2(*native[::-1])+np.deg2rad(delta);Q=Rotation.from_euler('z',yaw).as_matrix();goal=W.copy();goal[:3,:3]=Q@W[:3,:3];goal[:3,3]=center+Q@offset
            ident=str(7100+j*10+i);np.savez(dr/(ident+'.npz'),wrist=goal,fingers=ww['local'][t,:,:3,:3]);label='proto:'+ident
            with contextlib.redirect_stdout(io.StringIO()):solve(k,name,s,label,32)
            zt=np.load(out/('reach'+label)/'final'/k/'reach.npz');sel=(zt['i']>=b)&(zt['i']<end);err=np.linalg.norm(zt['err'][sel],axis=1)*1000
            score=np.quantile(err,.8)+.22*err.max()+(.045*abs(delta) if name=='pot' else .018*abs(delta));opts.append((score,label))
    for variant,(score,label) in zip(['wine','wine2'],sorted(opts)[:2]):
        print('selected',k,variant,label,score,flush=True);solve(k,name,s,label,1);dest=out/('pour-seed-'+variant)/'final'/k;dest.mkdir(parents=True,exist_ok=True)
        for filename in ['worker.npz','source.json']:shutil.copy2(out/('reach'+label)/'final'/k/filename,dest/filename)
if __name__=='__main__':
    with threadpool_limits(1):seed(sys.argv[2])
