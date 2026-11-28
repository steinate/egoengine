"""Synthesize a collision-free native hand in the vessel frame, then transport that grasp."""
from feature import inputs,model
from refit import *
from quality import table_distance
from side_reach import solve as reach,threadpool_limits
from scipy.spatial.transform import Rotation
import contextlib,io,shutil
def create(k):
    name,s,(m,initial,h,G,event,b,end,tri,T,_,u)=inputs(k);F=model(k,tri,T,b);data=[];matrices=[];times=[];O=T@np.linalg.inv(T[b]);rng=np.random.default_rng(418);j=h.idx(s+'_Hand')
    for variant in ['seed-wine','seed-wine2','base','finish','wine','project']:
        fn=out/('pour-'+variant)/'final'/k/'worker.npz'
        if not fn.exists():continue
        dd=np.load(fn);l=dd['local'];g=h.fk(l,dd['world_transform']);ii=np.unique(np.linspace(b+3,end-4,16).astype(int))
        for i in ii:
            data.append(l[i]);matrices.append(np.linalg.inv(O[i])@g[i,j]);times.append(i)
    local=np.array(data);wrist=tensor(np.array(matrices));I=np.arange(len(local));N=len(I);A=ArmSkin(Human(),s,local,initial['world_transform']);J=A.js;old=A.body[:,J,:3,:3];native=A.rotations;params=A.params();fix=old@native(params).transpose(-1,-2);A.rotations=lambda q:fix@native(q);groups=[np.flatnonzero(np.isin(A.dom,J[4+i*3:7+i*3])) for i in range(5)];idx=torch.arange(N,device=wrist.device);wj=A.ids[j]
    dangle=torch.zeros((N,3),device=wrist.device,requires_grad=True);translation=torch.zeros_like(dangle).requires_grad_();fingers=params[:,9:].clone().detach().requires_grad_();lo=tensor(np.r_[[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4)]*D);hi=tensor(np.r_[[55,69,82,100,82],np.tile([20,94,100],4)]*D)
    # Translate the source as a rigid hand around the registered vertical feature.
    cent=tensor(F['center']);dirs=tensor(F['dirs']);prof=tensor(F['profile']);zs=tensor(F['z']);cs=tensor(F['centers']);z0=float(F['z0']);z1=float(F['z1']);fit=read(Path(m['layout'])/'fit.json');eye4=tensor(np.broadcast_to(np.eye(4),(N,4,4)).copy());grid=(tensor(F['grid'])[None,None],tensor(F['lo']),tensor(F['hi']),eye4)
    def query(cols=None):
        q=torch.cat([params[:,:9],fingers.clamp(lo,hi)],1);p,g=A.vertices(I,q,None if cols is None else A.coeff[:,cols].contiguous());W=g[:,wj];rot=wrist[:,:3,:3]@rotation(dangle);trans=wrist[:,:3,3]+translation
        return ((p-W[:,None,:3,3])@W[:,:3,:3])@rot.transpose(1,2)+trans[:,None],q,rot,trans
    with torch.no_grad():
        p,_,_,_=query();thumb=p[:,groups[0]].mean(1);other=p[:,np.concatenate(groups[1:])].mean(1);v=thumb-other;ang=torch.atan2(v[:,1],v[:,0])
        middle=(thumb+other)/2;translation.copy_((cent-middle).clamp(-.095,.095));off=wrist[:,:2,3]-middle[:,:2];translation[:,:2]+=.010*off/off.norm(dim=1,keepdim=True).clamp_min(.001)
    a=ang[:,None]+tensor(np.deg2rad([0,142,163,186,206])*(1 if s=='R' else -1));ray=torch.stack([a.cos(),a.sin()],2);hz=tensor(np.array([.54,.81,.63,.44,.23])*(z1-z0)+z0)
    az=dirs.T;rad=(prof[torch.searchsorted(zs,hz)][None]/(ray@az).clamp_min(.001)).amin(2);anchor=torch.cat([cs[torch.searchsorted(zs,hz)][None]+(rad+.00065)[:,:,None]*ray,hz[None,:,None].expand(N,-1,-1)],2)
    opt=torch.optim.Adam([{'params':[translation],'lr':.0028},{'params':[dangle],'lr':.018},{'params':[fingers],'lr':.025}]);cols=None
    for it in range(1200):
        if it in (460,795,1010):
            for pg in opt.param_groups:pg['lr']*=.43
        if it%40==0:
            with torch.no_grad():
                p,*_=query();sd=sdf(p,grid);crit=sd.topk(12,1,largest=False).indices.unique().cpu().numpy();cols=np.unique(np.concatenate([crit,np.arange(0,len(A.dom),19)]+groups));ids=[np.searchsorted(cols,g) for g in groups]
        p,q,rot,trans=query(cols);sd=sdf(p,grid);wall=[];pin=[];allpin=[];pen=relu(.00005-sd.amin(1))
        for jg,gg in enumerate(ids):
            P=p[:,gg];z=P[:,:,2].clamp(z0,z1);ii=torch.searchsorted(zs,z.contiguous()).clamp(0,len(zs)-1);xy=P[:,:,:2]-cs[ii];uu=xy/xy.norm(dim=2,keepdim=True).clamp_min(.0001);bearing=torch.atan2(uu[:,:,1],uu[:,:,0]);jn=(torch.round(bearing*len(dirs)/(2*np.pi)).long()[:,:,None]+torch.arange(-15,16,3,device=ii.device))%len(dirs);ww=((xy[:,:,None,:]*dirs[jn]).sum(3)-prof[ii[:,:,None],jn]).amax(2)
            sector=(uu*ray[:,jg,None]).sum(2)
            wrap_error=(ww-.0006).abs()+relu(z0+.001-P[:,:,2])+relu(P[:,:,2]-z1+.001)+relu(.74-sector)*.028
            wall.append(wrap_error.topk(5,1,largest=False).values.mean(1));pin.append((P-anchor[:,jg,None]).norm(dim=2).topk(5,1,largest=False).values.mean(1))
        wa=torch.stack(wall,1);goal=torch.stack(pin,1);best=wa[:,1:].topk(2,largest=False).values
        balance=1. if it<240 else .05
        loss=(25000*pen.square()+11000*relu(wa[:,0]-.00045).square()+9000*relu(best-.00045).square().mean(1)+1200*balance*goal.square().mean(1)+.00012*(q-params).square().mean(1)+.004*translation.square().sum(1)+.00006*dangle.square().sum(1)).sum()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        p,q,rot,trans=query();sd=sdf(p,grid);rot=rot.cpu().numpy();trans=trans.cpu().numpy();q=A.rotations(q).cpu().numpy();P=p.cpu().numpy();dep=-sd.amin(1).cpu().numpy()*1000
    # Independently measure actual CAD contacts for each static pose.
    import open3d as o3
    from opposition import supported,opposed
    xyz=tri@T[b,:3,:3].T+T[b,:3,3];use=(xyz[:,:,2].max(1)>z0-.009)&(xyz[:,:,2].min(1)<z1+.009)&(np.linalg.norm(xyz[:,:,:2]-F['center'][:2],axis=2).min(1)<.030);mesh=xyz[use];scene=o3.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(np.ascontiguousarray(mesh.reshape(-1,3),'f'),np.arange(mesh.size//3,dtype='uint32').reshape(-1,3))
    cp=scene.compute_closest_points(o3.core.Tensor(np.ascontiguousarray(P,'f')),nthreads=2);nr=cp['primitive_normals'].numpy();cp=cp['points'].numpy();gap=np.linalg.norm(P-cp,axis=2);candidates=[]
    for i in I:
        z=cp[i,:,2];ii=np.searchsorted(F['z'],z).clip(0,len(F['z'])-1);xy=cp[i,:,:2]-F['centers'][ii];dot=(nr[i,:,:2]*xy).sum(1)/np.maximum(.00001,np.linalg.norm(xy,axis=1));mask=(z>=z0)&(z<=z1)&(gap[i]<.0030)&(sd[i].cpu().numpy()>-.0025)&(abs(dot)>.5)&((xy@F['dirs'].T-F['profile'][ii]).max(1)>-.0019);nn=nr[i].copy();nn[dot<0]*=-1
        reg=[supported(cp[i,gr[mask[gr]]],nn[gr[mask[gr]]],.016) for gr in groups];count=sum(opposed([reg[0],r]) for r in reg[1:]);candidates.append((20*max(0,dep[i]-1.25)+25*(count<2)+100*(count==0)+max(0,dep[i])-.16*count,i,count))
    lib=out/'library'/k;lib.mkdir(parents=True,exist_ok=True);opts=[];allc=sorted(candidates)
    print('static',k,[(round(dep[i],2),n) for _,i,n in allc[:8]],flush=True)
    for score,i,count in allc[:22]:
        lab='proto:'+str(8200+i);M=np.eye(4);M[:3,:3]=rot[i];M[:3,3]=trans[i];fingers_=local[i,:,:3,:3].copy();fingers_[J]=q[i];np.savez(lib/(lab.split(':')[1]+'.npz'),wrist=M,fingers=fingers_)
        with contextlib.redirect_stdout(io.StringIO()):reach(k,name,s,lab,26)
        rr=np.load(out/('reach'+lab)/'final'/k/'reach.npz');sel=(rr['i']>=b)&(rr['i']<end);err=np.linalg.norm(rr['err'][sel],axis=1)*1000;opts.append((score+np.quantile(err,.9)+.4*err.max(),lab,i))
    for v,(score,lab,i) in zip(['rigid','rigid2','rigid3'],sorted(opts)[:3]):
        print('carry',k,v,lab,score,flush=True);reach(k,name,s,lab,1);p=out/('reach'+lab)/'final'/k;dst=out/('pour-'+v)/'final'/k;dst.mkdir(exist_ok=True,parents=True)
        for nm in ['worker.npz','source.json']:shutil.copy2(p/nm,dst/nm)
        np.savez(dst/'grip.npz',angle=float(ang[i]),proto=int(lab.split(':')[1]))
if __name__=='__main__':
    with threadpool_limits(1):create(sys.argv[2])
