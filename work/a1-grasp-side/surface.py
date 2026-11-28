"""Refine all native skin vertices against the moving solid and opposing surface regions."""
from refit import *
from scene_contacts import field as voxel
from patches import Patches,LocalPatches
from scipy.ndimage import maximum_filter1d
from scipy.ndimage import gaussian_filter1d
from joints import exp,logrot
def process(k,name,side,source,dest):
 m,orig,h,G,e,b,end,tri,T,c,u=frames(k,name,side);f=out/source/'final'/k;d=dict(np.load(f/'worker.npz'));A=ArmSkin(Human(),side,d['local'],d['world_transform'],True);N=len(G);fi=np.arange(N);J=A.js;nativ=A.rotations
 q0=A.params();rel=A.rest[2].cpu().numpy().T@d['local'][:,J[2],:3,:3];el=euler(rel,'XYZ');q0[:,5]=tensor(el[:,0]);q0=torch.cat([q0,tensor(el[:,1:2])],1)
 def raw(x):
    R=nativ(x[:,:26]);r=torch.zeros_like(x[:,:3]);r[:,1]=x[:,26];M=R.clone();M[:,2]=R[:,2]@rotation(r);return M
 old=A.body[:,J,:3,:3].clone();corr=old@raw(q0).transpose(-1,-2)
 def rots(x):return corr@raw(x)
 A.rotations=rots;js=J;bone=tensor(h.rest[js[2],:3,3]/np.linalg.norm(h.rest[js[2],:3,3]))
 lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
 def bound(q):
    q=q.clamp(lo,hi);sh=q[:,2:5];sh=sh/(sh.norm(dim=1,keepdim=True)/(154.5*D)).clamp_min(1);cl=q[:,:2];return torch.cat([cl/(cl.norm(dim=1,keepdim=True)/(42.7*D)).clamp_min(1),project_shoulder(sh,bone,89.2*D),q[:,5:]],1)
 tablefit=read(Path(m['layout'])/'fit.json') if m.get('layout') and dest=='repair_table' else None
 from quality import table_distance
 wine=name=='decanter';hold=(fi>=b)&(fi<end);holdt=tensor(hold);pre=tensor((fi>=max(0,b-19))&(fi<=b+5));own=tensor(u);center=tensor(c);ts=tensor(T);axisobj=T@np.linalg.inv(T[b]);tt=tensor(axisobj);xyz=tri@T[b,:3,:3].T+T[b,:3,3]
 groups=[np.flatnonzero(np.isin(A.dom,J[4+j*3:7+j*3])) for j in range(5)]
 if wine:
    ext=Exterior(tri,T[0,2,:3])
    def field(p):return ext.distance((p-ts[:,None,:3,3])@ts[:,:3,:3])
 else:
    grid,lo_,hi_=voxel(xyz,out/(k+'-'+name+'-metric.npz'));geom=(tensor(grid)[None,None],tensor(lo_),tensor(hi_),tt)
    def field(p):return sdf(p,geom)
 wrist=A.ids[J[3]];mids=[A.ids[h.idx(side+'_'+f+'1')] for f in ['Index','Mid','Ring','Pinky']]
 cols=np.unique(np.r_[np.arange(0,len(A.dom),11),0,1,2,3,4]);cf=A.coeff[:,cols]
 delta=torch.zeros_like(q0).requires_grad_();opt=torch.optim.Adam([delta],lr=.0045);limits=tensor(h.cap[J]*D);co=tensor(smooth((fi-(b-78))/20)*(smooth((end+55-fi)/20) if end<N else 1))[:,None];active=tensor((fi>=b-70)&(fi<end+55))
 if dest.startswith('repair'):
    z=np.load(f/'native-contacts-after.npz');failed=np.zeros(N);failed[b:end]=~z['patch_opposed'];failed[max(0,b-20):end]=np.maximum(failed[max(0,b-20):end],z['depth']>3.2)
    if tablefit:
        initial,_=A.vertices();table_depth=table_distance(initial,tablefit).amin(1).cpu().numpy();failed=np.maximum(failed,(table_depth<.001).astype(float));del initial
    repair=tensor(gaussian_filter1d(maximum_filter1d(failed,13),2.,mode='nearest'))[:,None];co=co*repair
 def vals():
    return q0+(bound(q0+delta)-q0)*co
 with torch.no_grad():
    pp,gg=A.vertices();baseW=gg[:,wrist].detach();pivot=int(min(b+30,end-1));cen=np.asarray(c)
    # In the object frame retain the grasp's thumb sector, but allow sliding within the neck.
    pp0=pp[pivot].cpu().numpy();M=np.linalg.inv(axisobj[pivot]);rr=pp0@M[:3,:3].T+M[:3,3]
    if wine:
       ray=(rr[groups[0]].mean(0)-cen);ray[2]=0
    else:
       ray=np.cross([0.,0,1.],u);ray*=np.sign((rr[groups[0]].mean(0)-rr[groups[1]].mean(0))@ray) or 1
    ray=ray/np.linalg.norm(ray);rdir=tensor(ray)
    if dest.startswith(('patch','repair')):
        cand=(pp[b:end]-tt[b:end,None,:3,3])@tt[b:end,:3,:3]
        if dest.startswith('repair'):
           whole=((pp-tt[:,None,:3,3])@tt[:,:3,:3]).cpu().numpy();cad=LocalPatches(xyz,c,whole,groups)
        else:cad=Patches(xyz,c,cand.cpu().numpy(),groups)
    else:cad=None
    del pp
 def surfaces(p,ids):
    loc=(p-tt[:,None,:3,3])@tt[:,:3,:3];dist=field(p);rel=loc-center
    if wine:
       xyz=((p-ts[:,None,:3,3])@ts[:,:3,:3])@ext.basis;z=(xyz[:,:,2]-ext.h[0])/np.ptp(ext.h);height=relu(.475-z)+relu(z-.775)
    else:height=torch.zeros_like(dist)
    sec=(rel*rdir).sum(2);errs=[]
    for j in range(5):
       gp=np.flatnonzero(np.isin(ids,groups[j]));sector=sec[:,gp]*(1 if j==0 else -1)
       reach=(dist[:,gp]-.00085).abs()+relu((.012 if wine else .006)-sector)+height[:,gp]*.24
       errs.append(reach.topk(4,1,largest=False).values.mean(1))
    return dist,torch.stack(errs,1)
 for it in range(1350):
    if it in (520,850,1050):opt.param_groups[0]['lr']*=.55
    q=vals()
    if it%40==0:
       with torch.no_grad():
          P,_=A.vertices(fi,q);dp=field(P);ids=dp.topk(12,1,largest=False).indices.unique().cpu().numpy()
          if tablefit:
             low=table_distance(P,tablefit).topk(9,1,largest=False).indices.unique().cpu().numpy();ids=np.r_[ids,low]
          if cad is not None:
             if isinstance(cad,LocalPatches):sel,targets=cad.out,cad.targets
             else:sel,targets=cad.assign(((P-tt[:,None,:3,3])@tt[:,:3,:3]).cpu().numpy(),groups)
             targets=tensor(targets)@tt[:,:3,:3].transpose(1,2)+tt[:,None,:3,3];ids=np.r_[ids,sel.flatten()]
          cols=np.unique(np.concatenate([np.arange(0,len(A.dom),19),ids]+[arr[::2] for arr in groups]));cf=A.coeff[:,cols].contiguous();del P
    p,g=A.vertices(fi,q,cf);dd,er=surfaces(p,cols);pen=relu(-.00035-dd.amin(1));grip=torch.maximum(er[:,0],er[:,1:].amin(1));grip=relu(grip-.0007)*holdt
    if cad is not None:
        witness=p[torch.arange(N,device=q.device)[:,None],np.searchsorted(cols,sel)];gap=(witness-targets).norm(dim=2)
        grip=relu(gap.mean(1)-(.00025 if dest.startswith('repair') else .00085))*holdt
    loss=17000*pen.square().mean()+1200*pen.topk(12).values.square().mean()+8500*grip.square().mean()+400*grip.topk(10).values.square().mean()
    if tablefit:
       ground=relu(.0005-table_distance(p,tablefit).amin(1))*active;loss+=22000*ground.square().mean()+1200*ground.topk(12).values.square().mean()
    W=g[:,wrist];palm=.45*W[:,:3,3]+.55*g[:,mids,:3,3].mean(1)
    loss+=2400*(pre*(relu(.017-((palm-center)*own).sum(1)).square()+relu(.009-((W[:,:3,3]-center)*own).sum(1)).square())).mean()
    loss+=.025*(q-q0).square().mean()+1.5*torch.diff(q,n=2,dim=0).square().mean()+.025*(W[:,:3,:3]-baseW[:,:3,:3]).square().mean()+.75*(W[:,:3,3]-baseW[:,:3,3]).square().mean()
    mat=rots(q)
    for lag,col,wd in ((1,1,6.4),(15,2,68)):
       v=(mat[lag:]-mat[:-lag]).square().sum((-1,-2)).clamp_min(1e-10).sqrt()
       l=relu(v-2*2**.5*torch.sin(limits[:,col]*.477));loss+=18*l.square().amax()+5*l.square().sum(1).mean()
       sw=(W[lag:,:3,:3]-W[:-lag,:3,:3]).square().sum((1,2)).clamp_min(1e-12).sqrt()
       loss+=24*relu(sw-2*2**.5*np.sin(wd*D/2)).square().amax()
    opt.zero_grad();loss.backward();opt.step()
    if it%200==0:print(it,'peak mm',round(float(pen.max())*1e3,1),'grip95',round(float(grip[hold].quantile(.95))*1e3,2),flush=True)
 l=d['local'];l[:,J,:3,:3]=rots(vals()).detach().cpu().numpy();t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,l,t);ax=evaluate(h,l);bad={i for i,x in enumerate(sc) if (x>h.cap[i]+.03).any()}|{h.idx(z) for z,w in ax.items() if w['max_excess_deg']>.08};print('restore',[h.names[j] for j in bad],flush=True);restore(h,l,side,bad);dst=out/dest/'final'/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'source.json',read(f/'source.json'))
if __name__=='__main__':process(*sys.argv[2:7])
