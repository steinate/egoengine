"""Batched bounded contact projection with material-frame targets on the handle or neck."""
from feature import inputs,model
from refit import *
from quality import table_distance
from scipy.ndimage import gaussian_filter1d
def solve(k,version,dest,rounds):
    name,s,(m,orig,h,G,e,b,end,tri,T,_,u)=inputs(k);F=model(k,tri,T,b);folder=out/('pour-'+version)/'final'/k;d=dict(np.load(folder/'worker.npz'));A=ArmSkin(Human(),s,d['local'],d['world_transform']);J=A.js;fi=np.arange(len(G));N=len(fi);native=A.rotations
    init=A.params();el=euler(A.rest[2].cpu().numpy().T@d['local'][:,J[2],:3,:3],'XYZ');init[:,5]=tensor(el[:,0]);q0=torch.cat([init,tensor(el[:,1:2])],1);old=A.body[:,J,:3,:3]
    def raw(q):
        M=native(q[:,:26]);v=torch.zeros_like(q[:,:3]);v[:,1]=q[:,26];r=M.clone();r[:,2]=M[:,2]@rotation(v);return r
    fix=old@raw(q0).transpose(-1,-2);A.rotations=lambda q:fix@raw(q);q=q0.clone()
    tt=tensor(T@np.linalg.inv(T[b]));grid=(tensor(F['grid'])[None,None],tensor(F['lo']),tensor(F['hi']),tt);fit=read(Path(m['layout'])/'fit.json')
    group=[np.flatnonzero(np.isin(A.dom,J[4+j*3:7+j*3])) for j in range(5)];bone=tensor(h.rest[J[2],:3,3]/np.linalg.norm(h.rest[J[2],:3,3]));lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
    def bound(q):
        x=q.clamp(lo,hi);v=x[:,2:5];v=v/(v.norm(dim=1,keepdim=True)/(154.6*D)).clamp_min(1);cl=x[:,:2];return torch.cat([cl/(cl.norm(dim=1,keepdim=True)/(42.8*D)).clamp_min(1),project_shoulder(v,bone,89.2*D),x[:,5:]],1)
    z0,z1=F['z0'],F['z1'];zt=tensor(F['z']);prof=tensor(F['profile']);cent=tensor(F['centers']);dirs=tensor(F['dirs']);idxs=torch.arange(N,device=q.device)[:,None]
    hold=tensor(smooth((fi-b+22)/20)*smooth((end+13-fi)/13))[:,None];active=tensor(smooth((fi-max(0,b-76))/18)*(smooth((end+51-fi)/18) if end<N else 1))[:,None];eye=torch.eye(27,device=q.device);wij=A.ids[J[3]]
    angle=float(np.load(folder/'grip.npz')['angle']);rays=angle+np.deg2rad([0,145,165,185,205])*(1 if s=='R' else -1);rays=tensor(rays);hz=tensor(np.array([.53,.80,.62,.42,.24])*(z1-z0)+z0)
    def loc(p):return (p-tt[:,None,:3,3])@tt[:,:3,:3]
    for it in range(int(rounds)):
        V,gg=A.vertices(fi,q);P=loc(V);dep=sdf(V,grid);table=table_distance(V,fit);bad=[];selected=[];goals=[];errors=[]
        for jj in np.unique(A.dom):
            gr=np.flatnonzero(A.dom==jj);ii=dep[:,gr].topk(min(5,len(gr)),1,largest=False).indices;bad.append(torch.as_tensor(gr,device=q.device)[ii])
        floor=table.topk(6,1,largest=False).indices
        for j,gr in enumerate(group):
            v=P[:,gr];z=v[:,:,2].clamp(z0+.0015,z1-.0015);z=(z*.87+.13*hz[j]);ix=torch.searchsorted(zt,z.contiguous()).clamp(0,len(zt)-1);cc=cent[ix];xy=v[:,:,:2]-cc;ang=torch.atan2(xy[:,:,1],xy[:,:,0]);delta=torch.atan2(torch.sin(ang-rays[j]),torch.cos(ang-rays[j]));yaw=rays[j]+delta.clamp(-.73,.73);unit=torch.stack([yaw.cos(),yaw.sin()],2)
            dots=unit@dirs.T;radius=(prof[ix]/dots.clamp_min(.001)).amin(2);tar=torch.cat([cc+(radius+.0006)[:,:,None]*unit,z[:,:,None]],2)
            dist=(tar-v).norm(dim=2);rank=dist.topk(5,1,largest=False);selected.append(torch.as_tensor(gr,device=q.device)[rank.indices]);goals.append(tar[idxs,rank.indices]);errors.append(rank.values.mean(1))
        # Thumb and the two most reachable non-thumb digits carry most of the load.
        pref=torch.stack(errors[1:],1).topk(2,1,largest=False).indices;weights=torch.full((N,5),.27,device=q.device);weights[:,0]=1.;weights.scatter_(1,pref+1,1.);wt=weights.repeat_interleave(5,dim=1)
        ix=torch.cat(bad+[floor]+selected,1);cols,remap=torch.unique(ix,return_inverse=True);remap=remap.reshape(ix.shape);cf=A.coeff[:,cols].contiguous();nb=sum(x.shape[1] for x in bad);tar=torch.cat(goals,1)@tt[:,:3,:3].transpose(1,2)+tt[:,None,:3,3]
        sm=tensor(gaussian_filter1d(q.cpu().numpy(),1.5,axis=0,mode='nearest'))
        def residual(qv):
            p,_=A.vertices(fi,qv,cf);p=p[idxs,remap];sd=sdf(p[:,:nb],grid);ft=table_distance(p[:,nb:nb+6],fit)
            return torch.cat([relu(-sd-.0001)*2.4,relu(.0003-ft)*1.6,((p[:,nb+6:]-tar)*(wt*hold)[:,:,None]).flatten(1),(qv-q0)*.0009,(qv-sm)*(.010 if it<85 else .021)],1)
        f=residual(q);eps=.00045;Jac=torch.stack([(residual(q+row*eps)-f)/eps for row in eye],2);jt=Jac.transpose(1,2);grad=jt@f[:,:,None];H=jt@Jac+eye*.000055;blocked=((q<=lo+.0002)&(grad[:,:,0]>0))|((q>=hi-.0002)&(grad[:,:,0]<0));H*=~(blocked[:,:,None]|blocked[:,None,:]);H+=eye*blocked[:,None,:];dq=torch.linalg.solve(H,-grad*(~blocked[:,:,None]))[:,:,0];dq/=torch.maximum(torch.ones_like(dq[:,:1]),dq.abs().amax(1,keepdim=True)/.10)
        best=f.square().sum(1);base=q.clone()
        for step in (1.,.45,.15,.045):
            x=q0+active*(bound(base+dq*step)-q0);val=residual(x).square().sum(1);q=torch.where((val<best)[:,None],x,q);best=torch.minimum(val,best)
        if it%40==0:print(k,version,it,'peak mm',round(float(-dep.min())*1000,1),flush=True)
    dst=out/('pour-'+dest)/'final'/k;dst.mkdir(parents=True,exist_ok=True);q=tensor(gaussian_filter1d(q.cpu().numpy(),.92,axis=0,mode='nearest'));l=d['local'];l[:,J,:3,:3]=A.rotations(q).cpu().numpy();t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];ms,_=measure(h,l,t);ax=evaluate(h,l);bad={i for i,z in enumerate(ms) if (z>h.cap[i]+.03).any()}|{h.idx(z) for z,v in ax.items() if v['max_excess_deg']>.08};restore(h,l,s,bad);np.savez_compressed(dst/'worker.npz',**d);write(dst/'source.json',read(folder/'source.json'));np.savez(dst/'grip.npz',angle=angle)
if __name__=='__main__':
    with torch.no_grad():solve(*sys.argv[2:6])
