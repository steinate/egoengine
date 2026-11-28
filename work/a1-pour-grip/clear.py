"""Correct the tracked arm against solid clearance and measured native material contact patches."""
from feature import inputs,model
from refit import *
from quality import table_distance
from scipy.ndimage import gaussian_filter1d as blur, maximum_filter1d
from threadpoolctl import threadpool_limits
def solve(k,version,dest):
    name,s,(m,d0,h,G,e,b,end,tri,T,c,u)=inputs(k);F=model(k,tri,T,b);srcdir=out/('pour-'+version)/'final'/k
    d=dict(np.load(srcdir/'worker.npz'));f=np.load(srcdir/'feature-frames.npz');I=np.arange(len(T));N=len(I);sel=(I>=b)&(I<end);valid=np.flatnonzero(sel&f['opposed']&(f['multi']>=2)&(f['depth']<1.7))
    if not len(valid):valid=np.flatnonzero(sel&f['opposed'])
    assert len(valid)>0
    # Use the stable median object-relative wrist pose to pick the contact template.
    X=f['wrist'][valid];j=valid[np.argmin(np.linalg.norm(X-np.median(X,axis=0),axis=1)+.002*f['depth'][valid])]
    A=ArmSkin(Human(),s,d['local'],d['world_transform']);J=A.js;native=A.rotations;initial=A.params();el=euler(A.rest[2].cpu().numpy().T@d['local'][:,J[2],:3,:3],'XYZ');initial[:,5]=tensor(el[:,0]);q0=torch.cat([initial,tensor(el[:,1:2])],1);old=A.body[:,J,:3,:3]
    def raw(q):
        M=native(q[:,:26]);v=torch.zeros_like(q[:,:3]);v[:,1]=q[:,26];r=M.clone();r[:,2]=M[:,2]@rotation(v);return r
    fix=old@raw(q0).transpose(-1,-2);tt=tensor(T@np.linalg.inv(T[b]));grid=(tensor(F['grid'])[None,None],tensor(F['lo']),tensor(F['hi']));fit=read(Path(m['layout'])/'fit.json')
    lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
    A.rotations=lambda q:fix[j:j+1]@raw(q);vp,gp=A.vertices([j],q0[j:j+1]);p=((vp-tt[j,:3,3])@tt[j,:3,:3])[0].cpu().numpy();z=p[:,2];ix=np.searchsorted(F['z'],z).clip(0,len(F['z'])-1);rad=p[:,:2]-F['centers'][ix];wall=(rad@F['dirs'].T-F['profile'][ix]).max(1);score=abs(wall-.0004)+np.maximum(0,F['z0']-z)+np.maximum(0,z-F['z1'])
    groups=[np.flatnonzero(np.isin(A.dom,J[4+a*3:7+a*3])) for a in range(5)];patch=np.concatenate([gr[np.argsort(score[gr])[:5]] for gr in groups]);target=tensor(p[patch])[None]@tt[:,:3,:3].transpose(1,2)+tt[:,None,:3,3]
    # The recorded hold pose stays a soft goal. Penetration always generates a repulsive residual.
    bad=(f['depth']>.9)|(f['table']<.5)|(sel&((~f['opposed'])|(f['multi']<2)));priority=maximum_filter1d(bad.astype('f'),size=35)>0;active=np.flatnonzero(priority)
    if not len(active):active=np.array([b])
    n=len(active);qa=q0[active];orig=qa.clone();idx=torch.arange(n,device=qa.device)[:,None];eye=torch.eye(27,device=qa.device);A.rotations=lambda q:fix[active]@raw(q);hold=tensor(smooth((active-b+4)/4)*smooth((end+1-active)/2));reg=tensor(np.r_[np.full(9,.0025),np.full(17,.0018),.0025])
    if 'drop' in version:
        speed=np.r_[0,np.linalg.norm(np.diff(T[:,:3,3],axis=0),axis=1)]
        fall=next((i for i in range(end-8,min(end+2,N)) if speed[i]>.007),end)
        hold*=tensor(smooth((fall-active-1)/5))
    for it in range(100):
        pp,_=A.vertices(active,qa);sd=sdf(pp,(*grid,tt[active]));ft=table_distance(pp,fit);badcols=[]
        for bone in np.unique(A.dom):
            ids=np.flatnonzero(A.dom==bone);badcols.append(torch.as_tensor(ids,device=qa.device)[sd[:,ids].topk(min(4,len(ids)),1,largest=False).indices])
        floor=ft.topk(4,1,largest=False).indices;which=torch.cat(badcols+[floor,torch.as_tensor(patch,device=qa.device).expand(n,-1)],1);cols,remap=torch.unique(which,return_inverse=True);remap=remap.reshape(which.shape);cf=A.coeff[:,cols].contiguous();nc=which.shape[1]-4-len(patch);qs=q0.clone();qs[active]=qa
        smoothq=tensor(blur((qs-q0).cpu().numpy(),2,axis=0,mode='nearest'))[active]+orig
        def err(x):
            pp,_=A.vertices(active,x,cf);pp=pp[idx,remap];dist=sdf(pp[:,:nc],(*grid,tt[active]));ff=table_distance(pp[:,nc:nc+4],fit)
            return torch.cat([relu(.00020-dist)*3.5,relu(.0004-ff)*2,(pp[:,nc+4:]-target[active]).flatten(1)*hold[:,None]*.47,(x-orig)*reg,(x-smoothq)*.029],1)
        v=err(qa);jac=torch.stack([(err(qa+dr*.00045)-v)/.00045 for dr in eye],2);jt=jac.transpose(1,2);grad=jt@v[:,:,None];H=jt@jac+eye*.000045;blocked=((qa<=lo+.0002)&(grad[:,:,0]>0))|((qa>=hi-.0002)&(grad[:,:,0]<0));H*=~(blocked[:,:,None]|blocked[:,None,:]);H+=eye*blocked[:,None,:];dq=torch.linalg.solve(H,-grad*~blocked[:,:,None])[:,:,0];dq/=torch.maximum(torch.ones_like(dq[:,:1]),dq.abs().amax(1,keepdim=True)/.09)
        base=qa.clone();cost=v.square().sum(1)
        for alpha in (1.,.4,.13):
            new=(base+dq*alpha).clamp(lo,hi);val=err(new).square().sum(1);qa=torch.where((val<cost)[:,None],new,qa);cost=torch.minimum(cost,val)
    l=d['local'];qs=q0.clone();qs[active]=qa;delta=tensor(blur((qs-q0).cpu().numpy(),.95,axis=0,mode='nearest'));l[:,J,:3,:3]=(fix@raw(q0+delta)).cpu().numpy();t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];ms,_=measure(h,l,t);ax=evaluate(h,l);bad={i for i,z in enumerate(ms) if (z>h.cap[i]+.03).any()}|{h.idx(z) for z,v in ax.items() if v['max_excess_deg']>.08};restore(h,l,s,bad)
    destdir=out/('pour-'+dest)/'final'/k;destdir.mkdir(parents=True,exist_ok=True);np.savez_compressed(destdir/'worker.npz',**d);write(destdir/'source.json',read(srcdir/'source.json'));print(k,version,dest,'active',n,'material exemplar',j,'projected',[h.names[i] for i in bad],flush=True)
if __name__=='__main__':
    with torch.no_grad(),threadpool_limits(1):solve(*sys.argv[2:5])
