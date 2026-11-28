"""Refine measured skin witnesses on the shaft and desk with bounded, damped native IK."""
from pinch import *
from joints import geo
from scipy.ndimage import maximum_filter1d

def correct(k,variant,release):
    base,c,T,pts=geometry(k);b,e,s=c['begin'],c['end'],c['side'];h=Rig(RUN);prior=ROOT/variant/'final'/k;cfg=read(prior/'pinch.json');d=dict(np.load(prior/'worker.npz'));local=d['local'];arm=ArmSkin(Human(),s,local,d['world_transform'],True);N=len(local);I=np.arange(N);norm=np.array(cfg['thumb_outward']);targ=np.array(cfg['surface_targets_m']);ymin,ymax=targ[:,1].min()-.018,targ[:,1].max()+.018;grid=np.linspace(ymin,ymax,64);sec=np.stack([np.r_[cc[[0,2]],rr] for cc,rr in (shaft(pts,y) for y in grid)]);floor=read(RUN/'a1-layout'/k/'fit.json')['table_corners'][0][2];dom=arm.dom
    q0=arm.params().cpu().numpy();el=euler(h.rest[arm.js[2],:3,:3].T@local[:,arm.js[2],:3,:3],'XYZ');q0[:,5]=el[:,0];q0=tensor(np.c_[q0,el[:,1]]);q=q0.clone();ro=arm.rotations
    def rotations(q):
        r=ro(q[:,:26]);z=torch.zeros_like(q[:,:3]);z[:,1]=q[:,26];return torch.cat([r[:,:2],(r[:,2]@rotation(z))[:,None],r[:,3:]],1)
    arm.rotations=rotations
    low=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);high=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
    names=cfg['digit_order'];ids=[np.flatnonzero(dom==h.idx(s+'_'+f+'3')) for f in names];groups=np.full(len(dom),5)
    for j,fn in enumerate(names):groups[np.isin(dom,[h.idx(s+'_'+fn+str(t)) for t in (1,2,3)])]=j
    eye=tensor(np.eye(27));ii=np.arange(N);hold=(I>=b)&(I<e);fade=ramp((I-b+13)/13)*ramp((e+11-I)/11);bone=tensor(h.rest[arm.js[2],:3,3]/np.linalg.norm(h.rest[arm.js[2],:3,3]))
    def bound(v):
        v=v.clamp(low,high);sh=project_shoulder(v[:,2:5],bone,89.7*D);cl=v[:,:2];return torch.cat([cl/(cl.norm(dim=1,keepdim=True)/(42.95*D)).clamp_min(1),sh/(sh.norm(dim=1,keepdim=True)/(154.9*D)).clamp_min(1),v[:,5:]],1)
    # Each target is refreshed on the *current* skinned surface; normals point out of the measured section.
    def witnesses(q):
        p,_=arm.vertices(q=q);p=p.cpu().numpy();o=(p-T[:,None,:3,3])@T[:,:3,:3];y=o[:,:,1];cen=np.stack([np.interp(y,grid,sec[:,i]) for i in (0,1)],-1);r=np.stack([np.interp(y,grid,sec[:,i]) for i in (2,3)],-1).clip(.001);dv=o[:,:,[0,2]]-cen;length=np.linalg.norm(dv/r,axis=2);sd=(length-1)*r.min(2);normal=dv/r**2;normal/=np.linalg.norm(normal,axis=2,keepdims=True).clip(.000001);sided=dv@norm[[0,2]];inside=(y>=ymin)&(y<=ymax);vi=[];wt=[];goal=[]
        def witness(idx,j,delta,weight,dir2):
            direction=np.zeros((N,3));direction[:,[0,2]]=dir2
            goal.append(p[ii,idx]+(T[:,:3,:3]@direction[:,:,None])[:,:,0]*delta[:,None]);vi.append(idx);wt.append(weight)
        for j,avail in enumerate(ids):
            sign=1 if j==0 else -1;sideval=sided[:,avail]*sign;cost=sd[:,avail]+2*np.maximum(-sideval+.0006,0)+.8*np.maximum(abs(y[:,avail]-targ[j,1])-.016,0)
            ix=avail[cost.argmin(1)];own=sided[ii,ix]*sign;dir2=normal[ii,ix].copy();wrong=own<.0005;dir2[wrong]=sign*norm[[0,2]];move=.00045-sd[ii,ix];move[wrong]=np.maximum(.0015,r[ii,ix].min(1)[wrong]-own[wrong]);witness(ix,j,move.clip(-.012,.012),fade*2.2,dir2)
        for j in range(6):
            avail=np.flatnonzero(groups==j);which=np.where(inside[:,avail],sd[:,avail],1.).argmin(1);ix=avail[which];dir2=normal[ii,ix].copy();wrong=(sided[ii,ix]*(1 if j==0 else -1)<0)&(j<5)
            # A deeply interpenetrating pad must return to *its* side.
            if j<5:dir2[wrong]=(1 if j==0 else -1)*norm[[0,2]]
            move=np.maximum(.00015-sd[ii,ix],0);witness(ix,j,move.clip(0,.014),fade*(move>.00008)*3,dir2)
        ix=p[:,:,2].argmin(1);move=np.maximum(floor+.0004-p[ii,ix,2],0);xyz=p[ii,ix].copy();xyz[:,2]+=move;vi.append(ix);wt.append((move>.00001)*3.);goal.append(xyz)
        return np.stack(vi,1),tensor(np.stack(wt,1)),tensor(np.stack(goal,1))
    for i in range(64):
        indices,weights,goals=witnesses(q);co=arm.coeff.T[torch.as_tensor(indices,device=q.device)].transpose(1,2).contiguous()
        def position(x):
            _,g=arm.vertices(q=x,coef=arm.coeff[:,:1]);return (g[:,:,:3].transpose(1,2).reshape(N,3,-1)@co).transpose(1,2)
        p=position(q);jac=torch.stack([((position(q+.0003*di)-p)/.0003*weights[:,:,None]).reshape(N,-1) for di in eye],2);res=((goals-p)*weights[:,:,None]).reshape(N,-1,1);jt=jac.transpose(1,2)
        sm=tensor(gaussian_filter1d(q.cpu().numpy(),1.5,axis=0,mode='nearest'));H=jt@jac+eye*.0016;grad=jt@res+(.001*(sm-q)+.00004*(q0-q))[:,:,None];dq=torch.linalg.solve(H,grad)[:,:,0];q=bound(q+.72*dq/(dq.abs().amax(1,keepdim=True)/.055).clamp_min(1))
    ll=local.copy();ll[:,arm.js,:3,:3]=arm.rotations(q).cpu().numpy();w=arm.js[3]
    # Smooth the release in native joint axes and reapply the angular envelopes.
    for _ in range(10):
        g=h.fk(ll,d['world_transform']);R=g[:,w,:3,:3];a=geo(R[1:]@R[:-1].transpose(0,2,1));half=geo(R[15:]@R[:-15].transpose(0,2,1));bad=np.r_[np.flatnonzero(a>6.9)+.5,np.flatnonzero(half>71.8)+7.5]
        if not len(bad):break
        mask=np.exp(-.5*((I[:,None]-bad[None])/4.5)**2).max(1)
        for j in arm.js[:4]:
            x=logrot(h.rest[j,:3,:3].T@ll[:,j,:3,:3]);ll[:,j,:3,:3]=h.rest[j,:3,:3]@exp(x+mask[:,None]*(gaussian_filter1d(x,3.0,axis=0,mode='nearest')-x))
        restore(h,ll,s,{h.idx(n) for n,r in evaluate(h,ll).items() if r['max_excess_deg']>.06})
    t=np.load(RUN/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,ll,t);restore(h,ll,s,set(np.flatnonzero((sc>h.cap+.03).any(1)))|{h.idx(n) for n,r in evaluate(h,ll).items() if r['max_excess_deg']>.06})
    d['local']=ll;dst=ROOT/release/'final'/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);cfg.update(contact_ik=dict(seed=variant,solver='contact_ik.py',iterations=64,clearance_m=.00045),output_sha256=sha(dst/'worker.npz'));write(dst/'pinch.json',cfg)
if __name__=='__main__':correct(*sys.argv[1:4])
