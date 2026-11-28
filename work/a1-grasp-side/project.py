"""Frame-batched contact projection with anatomically bounded, continuous native rotations."""
from refit import *
from scipy.ndimage import gaussian_filter1d
from scene_contacts import field as voxel
from patches import Patches
from joints import logrot,exp
def process(k,name,s,source,dest,rounds):
 m,orig,h,G,e,b,end,tri,T,c,u=frames(k,name,s);folder=out/source/'final'/k;d=dict(np.load(folder/'worker.npz'));A=ArmSkin(Human(),s,d['local'],d['world_transform'],True);js=A.js;N=len(G);fi=np.arange(N);native=A.rotations;old=A.body[:,js,:3,:3].clone()
 init=A.params();el=euler(A.rest[2].cpu().numpy().T@d['local'][:,js[2],:3,:3],'XYZ');init[:,5]=tensor(el[:,0]);q0=torch.cat([init,tensor(el[:,1:2])],1)
 def raw(q):
    R=native(q[:,:26]);roll=torch.zeros_like(q[:,:3]);roll[:,1]=q[:,26];M=R.clone();M[:,2]=R[:,2]@rotation(roll);return M
 corr=old@raw(q0).transpose(-1,-2);A.rotations=lambda q:corr@raw(q)
 q=q0.clone();wine=name=='decanter';groups=[np.flatnonzero(np.isin(A.dom,js[4+j*3:7+j*3])) for j in range(5)]
 tt=tensor(T@np.linalg.inv(T[b]));ts=tensor(T);xyz=tri@T[b,:3,:3].T+T[b,:3,3];u_=tensor(u);ctr=tensor(c);sz=tt[:,:3,:3];sg=tensor(np.asarray(1.));bidx=A.ids[js[3]];mids=[A.ids[h.idx(s+'_'+f+'1')] for f in ['Index','Mid','Ring','Pinky']]
 if wine:ext=Exterior(tri,T[0,2,:3])
 else:
    gd,lo_,hi_=voxel(xyz,out/(k+'-'+name+'-metric.npz'));geom=(tensor(gd)[None,None],tensor(lo_),tensor(hi_),tt)
 def signed(p):
    return ext.distance((p-ts[:,None,:3,3])@ts[:,:3,:3]) if wine else sdf(p,geom)
 def relpos(p):return (p-tt[:,None,:3,3])@sz-ctr
 with torch.no_grad():
    V,gg=A.vertices();W0=gg[:,bidx];fold=min(b+30,end-1);xx=relpos(V)[fold].cpu().numpy();ray=xx[groups[0]].mean(0);ray[2]=0
    if not wine:
       ray=np.cross([0,0,1.],u);ray*=np.sign((xx[groups[0]].mean(0)-xx[groups[1]].mean(0))@ray) or 1
    ray=tensor(ray/np.linalg.norm(ray));
    cad=Patches(xyz,c,(relpos(V)[b:end]+ctr).cpu().numpy(),groups) if dest.startswith('cad') else None
    del V
 def score(p,sd):
    pos=relpos(p);sec=(pos*ray).sum(2)
    if wine:
        coords=((p-ts[:,None,:3,3])@ts[:,:3,:3])@ext.basis;z=(coords[:,:,2]-ext.h[0])/np.ptp(ext.h);ht=(relu(.472-z)+relu(z-.778))*.30
    else:ht=0*sec
    return sec,ht
 idt=torch.arange(N,device=q.device)[:,None];hold=tensor((fi>=b)&(fi<end))[:,None];pre=tensor((fi>=max(b-25,0))&(fi<b+12))[:,None];bone=tensor(h.rest[js[2],:3,3]/np.linalg.norm(h.rest[js[2],:3,3]))
 lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
 def bound(q):
    x=q.clamp(lo,hi);sh=x[:,2:5];sh=sh/(sh.norm(dim=1,keepdim=True)/(154.7*D)).clamp_min(1);cl=x[:,:2];return torch.cat([cl/(cl.norm(dim=1,keepdim=True)/(42.8*D)).clamp_min(1),project_shoulder(sh,bone,89.4*D),x[:,5:]],1)
 eye=torch.eye(q.shape[1],device=q.device);active=tensor(smooth((fi-(b-78))/18)*(smooth((end+55-fi)/18) if end<N else 1))[:,None];sm=q0
 for it in range(int(rounds)):
    V,gg=A.vertices(fi,q);dd=signed(V);sec,ht=score(V,dd);bad=[];pick=[];pts=[]
    for jj in np.unique(A.dom):
       gr=np.flatnonzero(A.dom==jj);z=dd[:,gr].topk(min(4,len(gr)),largest=False).indices;bad.append(torch.as_tensor(gr,device=q.device)[z])
    for j,gr in enumerate(groups):
       er=(dd[:,gr]-.0008).abs()+ht[:,gr]+relu((.010 if wine else .004)-sec[:,gr]*(1 if j==0 else -1))
       zz=er.topk(6,largest=False);pts.append(zz.values.mean(1));pick.append(torch.as_tensor(gr,device=q.device)[zz.indices])
    ranks=torch.stack(pts[1:],1).argmin(1);chosen=torch.cat([pick[0],torch.stack(pick[1:],1)[idt[:,0],ranks]],1)
    if cad is not None:
       if it%6==0:
          chosen_np,targets=cad.assign((relpos(V)+ctr).cpu().numpy(),groups);assign=torch.as_tensor(chosen_np,device=q.device);ttarget=tensor(targets)@sz.transpose(1,2)+tt[:,None,:3,3]
       chosen=assign
    bad=torch.cat(bad,1);allids=torch.cat([bad,chosen],1);cols,indices=torch.unique(allids,return_inverse=True);inds=indices.reshape(allids.shape);cf=A.coeff[:,cols].contiguous();nb=bad.shape[1];chart=tensor(np.array([1]*6+[-1]*6))
    def residual(x):
       P,g=A.vertices(fi,x,cf);p=P[idt,inds];sd=signed(p);se,ht=score(p,sd);w=g[:,bidx,:3,3];palm=.45*w+.55*g[:,mids,:3,3].mean(1);dr=sd[:,nb:]
       touch=((p[:,nb:]-ttarget)*hold[:,:,None]).flatten(1)*1.3 if cad is not None else torch.cat([(dr-.00075)*hold,ht[:,nb:]*hold,relu((.011 if wine else .005)-se[:,nb:]*chart)*hold*.8],1)
       return torch.cat((relu(-.001-sd[:,:nb])*1.8,touch, relu(.021-((palm-ctr)*u_).sum(1,keepdim=True))*pre, relu(.012-((w-ctr)*u_).sum(1,keepdim=True))*pre, (x-q0)*.0004,(x-sm)*(.006 if it<55 else .015)),1)
    if it%2==0:sm=tensor(gaussian_filter1d(q.cpu().numpy(),1.5,axis=0,mode='nearest'))
    f=residual(q);eps=.0005;Jac=torch.stack([(residual(q+row*eps)-f)/eps for row in eye],2);jt=Jac.transpose(1,2);grad=(jt@f[:,:,None]);H=jt@Jac+eye*.000045;blocked=((q<=lo+.0003)&(grad[:,:,0]>0))|((q>=hi-.0003)&(grad[:,:,0]<0));H*=~(blocked[:,:,None]|blocked[:,None,:]);H+=eye*blocked[:,None,:];delta=torch.linalg.solve(H,-grad*(~blocked[:,:,None]))[:,:,0];delta/=torch.maximum(torch.ones_like(delta[:,:1]),delta.abs().amax(1,keepdim=True)/.10)
    best=f.square().sum(1);x0=q.clone()
    for a in (1.,.42,.17,.05):
       x=q0+active*(bound(x0+a*delta)-q0);r=residual(x).square().sum(1);ok=r<best;q=torch.where(ok[:,None],x,q);best=torch.minimum(r,best)
    if it%25==0:print(it,'peak mm',round(-float(dd.min())*1000,2),'grip95',round(float(torch.maximum(pts[0],torch.stack(pts[1:],1).amin(1))[b:end].quantile(.95))*1e3,1),flush=True)
 dst=out/dest/'final'/k;dst.mkdir(parents=True,exist_ok=True);l=d['local'];vel=gaussian_filter1d(q.cpu().numpy(),.85,axis=0,mode='nearest');r=A.rotations(tensor(vel)).cpu().numpy();l[:,js,:3,:3]=r;t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];metrics,_=measure(h,l,t);ax=evaluate(h,l);affected={i for i,z in enumerate(metrics) if (z>h.cap[i]+.03).any()}|{h.idx(z) for z,v in ax.items() if v['max_excess_deg']>.08};restore(h,l,s,affected);np.savez_compressed(dst/'worker.npz',**d);write(dst/'source.json',read(folder/'source.json'))
if __name__=='__main__':
 with torch.no_grad():process(*sys.argv[2:8])
