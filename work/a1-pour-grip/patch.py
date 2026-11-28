"""A smooth, finite-support correction for hand withdrawal at the recorded release."""
from feature import inputs,model
from refit import *
from quality import table_distance
from threadpoolctl import threadpool_limits
from scipy.ndimage import maximum_filter1d
def patch(k,version,dest,strength):
    name,s,(m,d0,h,G,e,b,end,tri,T,_,_)=inputs(k);F=model(k,tri,T,b);source=out/('pour-'+version)/'final'/k;d=dict(np.load(source/'worker.npz'));audit=np.load(source/'feature-frames.npz');I=np.arange(len(T));bad=np.flatnonzero(audit['depth']>2.6);chunks=np.split(bad,np.flatnonzero(np.diff(bad)>34)+1);fit=read(Path(m['layout'])/'fit.json');factor=float(strength)
    for chunk in chunks:
        if not len(chunk):continue
        a=max(0,int(chunk[0])-19);z=min(len(T),int(chunk[-1])+22);ix=I[a:z];n=len(ix);A=ArmSkin(Human(),s,d['local'][ix],d['world_transform']);J=A.js;native=A.rotations;initial=A.params();el=euler(A.rest[2].cpu().numpy().T@d['local'][ix][:,J[2],:3,:3],'XYZ');initial[:,5]=tensor(el[:,0]);q0=torch.cat([initial,tensor(el[:,1:2])],1)
        def raw(q):
            M=native(q[:,:26]);v=torch.zeros_like(q[:,:3]);v[:,1]=q[:,26];r=M.clone();r[:,2]=M[:,2]@rotation(v);return r
        fix=A.body[:,J,:3,:3]@raw(q0).transpose(-1,-2);A.rotations=lambda q:fix@raw(q);tt=tensor((T@np.linalg.inv(T[b]))[ix]);grid=(tensor(F['grid'])[None,None],tensor(F['lo']),tensor(F['hi']),tt);idx=np.arange(n);caps=tensor(h.cap[J]*D);wj=A.ids[J[3]]
        lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
        knots=np.arange(a,z+4,4);basis=np.exp(-.5*((ix[:,None]-knots[None])/3.7)**2);basis/=basis.sum(1)[:,None];basis*=((smooth((ix-a)/8) if a else 1)*(smooth((z-ix-1)/8) if z<len(T) else 1))[:,None];basis=tensor(basis);param=torch.zeros((len(knots),27),device=tt.device,requires_grad=True);opt=torch.optim.Adam([param],lr=.009)
        with torch.no_grad():
            p,g=A.vertices();local=((p-tt[:,None,:3,3])@tt[:,:3,:3]);groups=[np.flatnonzero(np.isin(A.dom,J[4+i*3:7+i*3])) for i in range(5)];good=np.flatnonzero((audit['depth'][ix]<2.2)&audit['opposed'][ix]&(ix>=b)&(ix<end));ref=int(good[np.argmin(abs(ix[good]-chunk[0]))]) if len(good) else n//2;pp=local[ref].cpu().numpy();zz=pp[:,2];ii=np.searchsorted(F['z'],zz).clip(0,len(F['z'])-1);wall=((pp[:,:2]-F['centers'][ii])@F['dirs'].T-F['profile'][ii]).max(1);val=abs(wall)+np.maximum(0,F['z0']-zz)+np.maximum(0,zz-F['z1']);pads=np.concatenate([gr[np.argsort(val[gr])[:4]] for gr in groups]);goal=local[ref,pads][None]@tt[:,:3,:3].transpose(1,2)+tt[:,None,:3,3];speed=np.r_[0,np.linalg.norm(np.diff(T[:,:3,3],axis=0),axis=1)];drop=next((i for i in range(end-8,min(end+2,len(T))) if speed[i]>.007),end);hold=tensor(smooth((ix-b+4)/4)*smooth((drop-ix-1)/6))
        for it in range(560):
            if it in [210,380,460]:
                opt.param_groups[0]['lr']*=.51
            q=(q0+basis@param).clamp(lo,hi)
            if it%28==0:
                with torch.no_grad():
                    p,g=A.vertices(idx,q);sd=sdf(p,grid);floor=table_distance(p,fit);cols=np.unique(np.r_[sd.topk(16,1,largest=False).indices.cpu().numpy().ravel(),floor.topk(5,1,largest=False).indices.cpu().numpy().ravel(),pads,np.arange(0,len(A.dom),27)]);cf=A.coeff[:,cols].contiguous();pd=np.searchsorted(cols,pads)
            p,g=A.vertices(idx,q,cf);sd=sdf(p,grid);floor=table_distance(p,fit);dep=relu(.00018-sd.amin(1));miss=relu((p[:,pd]-goal).norm(dim=2)-.0015)*hold[:,None]
            loss=(dep.square().amax()+dep.square().mean()*1.8)*65000+relu(.0003-floor.amin(1)).square().amax()*42000+miss.square().mean()*1900*factor+(q-q0).square().mean()*.045+torch.diff(q-q0,n=2,dim=0).square().mean()*1.5
            R=A.rotations(q);w=g[:,wj,:3,:3]
            for lag,col,cap in [(1,1,6.9),(15,2,71.)]:
                if n<=lag:continue
                change=(R[lag:]-R[:-lag]).square().sum((-1,-2)).clamp_min(1e-10).sqrt();wchange=(w[lag:]-w[:-lag]).square().sum((1,2)).clamp_min(1e-10).sqrt();loss+=42*relu(change-2*2**.5*torch.sin(caps[:,col]*.499)).square().amax()+26*relu(wchange-2*2**.5*np.sin(cap*D/2)).square().amax()
            opt.zero_grad();loss.backward();opt.step()
        q=(q0+basis@param).clamp(lo,hi);d['local'][a:z,J,:3,:3]=A.rotations(q).detach().cpu().numpy()
    l=d['local'];t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];ms,_=measure(h,l,t);ax=evaluate(h,l);bad={i for i,z in enumerate(ms) if (z>h.cap[i]+.025).any()}|{h.idx(z) for z,v in ax.items() if v['max_excess_deg']>.075};restore(h,l,s,bad);dst=out/('pour-'+dest)/'final'/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'source.json',read(source/'source.json'));print(k,dest,[h.names[i] for i in bad],flush=True)
if __name__=='__main__':
    with threadpool_limits(1):patch(*sys.argv[2:6])
