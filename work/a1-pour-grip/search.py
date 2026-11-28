"""Search the space of actual opposed grasps for ones reachable along the entire poured arc."""
from feature import inputs, model
from refit import *
from side_reach import threadpool_limits
from scipy.spatial.transform import Rotation
from scipy.ndimage import map_coordinates
def rank(m,g,d,h,T,s,b,end,W):
    js=[h.idx(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')];times=np.unique(np.r_[b,np.arange(b,end,26),end-1]);idx=np.tile(times,len(W));n=len(idx);r=tensor(h.rest[js,:3,:3]);p=tensor(g[idx,h.parents[js[0]]]);trans=tensor(d['local'][idx][:,js][:,:,:3,3]);goal=tensor(((T[times]@np.linalg.inv(T[b]))[None]@W[:,None]).reshape(n,4,4))
    rr=h.rest[js,:3,:3].transpose(0,2,1)@d['local'][idx][:,js,:3,:3];q=tensor(np.c_[euler(rr[:,0],'XZY')[:,:2],Rotation.from_matrix(rr[:,1]).as_rotvec(),euler(rr[:,2],'XYZ')[:,:2],euler(rr[:,3],'YXZ')]);bone=tensor(h.rest[js[2],:3,3]);bone=bone/bone.norm();lo=tensor(np.array([-10,-24,-155,-155,-155,3,-81,-45,-21,-41])*D);hi=tensor(np.array([38,24,155,155,155,143,81,45,21,41])*D);axis=torch.eye(3,device=q.device)
    def residual(q):
        def spin(j,v):return rotation(v[:,None]*axis[j])
        sh=q[:,2:5];R=[spin(0,q[:,0])@spin(2,q[:,1]),rotation(sh),spin(0,q[:,5])@spin(1,q[:,6]),spin(1,q[:,7])@spin(0,q[:,8])@spin(2,q[:,9])];rot=p[:,:3,:3];x=p[:,:3,3]
        for a in range(4):x=x+(rot@trans[:,a,:,None])[:,:,0];rot=rot@r[a]@R[a]
        ang=sh.norm(dim=1).clamp_min(.00001);tw=2*torch.atan2((sh@bone)*torch.sin(ang*.5)/ang,torch.cos(ang*.5)).abs()
        return torch.cat([x-goal[:,:3,3],.065*(rot-goal[:,:3,:3]).reshape(n,9),relu(tw-89.15*D)[:,None]*.48,relu(ang-154.6*D)[:,None]*.48,relu(q[:,:2].norm(dim=1)-42.7*D)[:,None]*.48],1)
    eye=torch.eye(10,device=q.device);q=q.clamp(lo,hi)
    for it in range(62):
        f=residual(q);J=torch.stack([(residual(q+row*.00045)-f)/.00045 for row in eye],2);jt=J.transpose(1,2);grad=jt@f[:,:,None];H=jt@J+eye*.000018;blocked=((q<lo+.0002)&(grad[:,:,0]>0))|((q>hi-.0002)&(grad[:,:,0]<0));H*=~(blocked[:,:,None]|blocked[:,None,:]);H+=eye*blocked[:,None,:];dq=torch.linalg.solve(H,-grad*~blocked[:,:,None])[:,:,0];q=(q+.85*dq/(dq.abs().amax(1,keepdim=True)/.16).clamp_min(1)).clamp(lo,hi)
    err=residual(q).norm(dim=1).reshape(len(W),-1).cpu().numpy()*1000
    return np.quantile(err,.93,axis=1)+.60*err.max(1),times,q.reshape(len(W),len(times),10).cpu().numpy()
def search(k):
    name,s,(m,d,h,g,e,b,end,tri,T,c,u)=inputs(k);F=model(k,tri,T,b);lib=out/'library'/k;files=sorted(lib.glob('82*.npz'));files=[files[i] for i in np.unique(np.linspace(0,len(files)-1,min(len(files),12)).astype(int))];data=[dict(np.load(f)) for f in files];n=len(data);J=h.idx(s+'_Hand');body=d['local'][np.full(n,b)].copy()
    for i,z in enumerate(data):
        for j,nm in enumerate(h.names):
            if nm.startswith(s+'_') and any(x in nm for x in ['Thumb','Index','Mid','Ring','Pinky']):body[i,j,:3,:3]=z['fingers'][j]
    A=ArmSkin(Human(),s,body,d['world_transform']);P,G=A.vertices();P=P.cpu().numpy();G=G[:,A.ids[J]].cpu().numpy();W=np.stack([x['wrist'] for x in data]);P=((P-G[:,None,:3,3])@G[:,:3,:3])@W[:,:3,:3].transpose(0,2,1)+W[:,None,:3,3];groups=[np.flatnonzero(np.isin(A.dom,A.js[4+3*j:7+3*j])) for j in range(5)]
    C=F['center'];opts=[];span=F['hi']-F['lo'];sz=np.array(F['grid'].shape[::-1])-1
    for i in range(n):
        for yaw in range(-165,181,15):
            for tilt in [-24,0,24]:
                w=W[i].copy();Q=Rotation.from_euler('zx',[yaw,tilt],degrees=True).as_matrix()
                pts=(P[i]-C)@Q.T+C
                for dz in (-.011,0.,.011):
                    hpos=pts+[0,0,dz];co=((hpos-F['lo'])/span*sz).T[::-1];sd=map_coordinates(F['grid'],co,order=1,mode='nearest');dep=max(0,-sd.min()*1000)
                    if dep>2.5:continue
                    means=[]
                    for ids in groups:
                        z=hpos[ids,2];ix=np.searchsorted(F['z'],z).clip(0,len(F['z'])-1);vec=hpos[ids,:2]-F['centers'][ix];wall=(vec@F['dirs'].T-F['profile'][ix]).max(1);good=(z>F['z0'])&(z<F['z1'])&(abs(wall)<.00275)&(sd[ids]>-.0024)
                        means.append(vec[good].mean(0) if good.sum()>=3 else np.zeros(2))
                    means=np.array(means);unit=means/np.maximum(np.linalg.norm(means,axis=1)[:,None],1e-7);count=((unit[1:]@unit[0])<-.45).sum()
                    if not count:continue
                    goal=w.copy();goal[:3,:3]=Q@w[:3,:3];goal[:3,3]=(w[:3,3]-C)@Q.T+C+[0,0,dz];opts.append((goal,i,dep,count,yaw,tilt,dz))
    rng=np.random.default_rng(513);ids=rng.permutation(len(opts))[:550];opts=[opts[i] for i in ids];assert opts,k
    scores=[];poses=[]
    for ii in range(0,len(opts),55):
        xx=opts[ii:ii+55];err,ts,q=rank(m,g,d,h,T,s,b,end,np.array([z[0] for z in xx]));scores.extend(err);poses.extend(q)
    scores=np.array(scores)+np.array([max(0,z[2]-.3)*2+.40*(4-z[3]) for z in opts]);chosen=[]
    for i in np.argsort(scores):
        z=opts[i]
        if any(np.linalg.norm(z[0][:3,3]-opts[j][0][:3,3])<.006 and np.linalg.norm(z[0][:3,:3]-opts[j][0][:3,:3])<.15 for j in chosen):continue
        chosen.append(i)
        if len(chosen)==5:break
    for a,i in enumerate(chosen):
        w,ix,dep,count,yaw,tilt,dz=opts[i];ident=9300+a;np.savez(lib/(str(ident)+'.npz'),wrist=w,fingers=data[ix]['fingers']);dest=out/('reachproto:'+str(ident))/'final'/k;dest.mkdir(exist_ok=True,parents=True);np.savez(dest/'reach.npz',i=ts,q=poses[i]);rr=out/('pour-broad'+str(a))/'final'/k;rr.mkdir(exist_ok=True,parents=True);np.savez(rr/'grip.npz',angle=0,proto=ident);write(rr/'source.json',m);print(k,a,'rank',round(scores[i],2),'static',round(dep,2),count,(yaw,tilt,dz),flush=True)
if __name__=='__main__':
    with torch.no_grad(),threadpool_limits(1):search(sys.argv[2])
