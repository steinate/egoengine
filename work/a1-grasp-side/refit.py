"""Optimize skin patches, wrist approach and the bounded arm against a replayed object."""
from targets import *
from solve import smooth
from replan import euler,D
from polish import restore
from joint_axes import evaluate
from shoulder import humeral
from joints import measure
import hashlib,torch
from torch.nn.functional import relu
sys.path.insert(0,str(run/'a1-hoi-quality'))
from quality import ArmSkin,Human,tensor
from solve_hoi import rotation,sdf
from humeral_bound import project_shoulder
from vessel_geometry import Exterior

def solve(k,name,side,method):
 m,d,h,g,e,b,end,tri,T,c,u=frames(k,name,side); wine=name=='decanter';sg=1 if side=='R' else -1
 ref=d['local'].copy();model=Human();folder=out/method/'final'/k;goal=np.load(folder/'goal.npz')
 seed=np.load(folder/'worker.npz')['local'].copy()
 if not wine:seed=ref.copy()
 A=ArmSkin(model,side,seed,d['world_transform'],True);N=len(ref);I=np.arange(N);js=A.js;widx=A.ids[js[3]]
 phase=smooth((I-max(0,b-43))/max(1,min(39,b-3)))*smooth((end+32-I)/32) if end<N else smooth((I-max(0,b-43))/max(1,min(39,b-3)))
 hold=((I>=b)&(I<end));near=(I>=max(b-23,0))&(I<min(b+19,N))
 rp=ref.copy();rp[:,js]=goal['local'][:,js];orig=ArmSkin(model,side,rp,d['world_transform'],True)
 cloud,G=orig.vertices();v0=cloud.detach().cpu().numpy();wr=G[:,widx].cpu().numpy();des=goal['wrist'];ideal=((v0-wr[:,None,:3,3])@wr[:,:3,:3])@des[:,:3,:3].transpose(0,2,1)+des[:,None,:3,3]
 # Express the shape in a metric object frame even for scaled USD models.
 xyz=tri@T[b,:3,:3].T+T[b,:3,3];obj=T@np.linalg.inv(T[b]);Tt=tensor(obj);inv=tensor(np.linalg.inv(obj));ctr=tensor(c);V=xyz.reshape(-1,3)
 groups=[np.flatnonzero(np.isin(A.dom,js[4+3*i:7+3*i])) for i in range(5)]
 sample=int(min(end-1,b+25));world=ideal[sample];Mi=np.linalg.inv(obj[sample]);base=world@Mi[:3,:3].T+Mi[:3,3]
 yaw_axis=np.array([0.,0.,1.]);forward=np.cross([0,0,1.],u)
 if wine:
    shape=Exterior(xyz,yaw_axis)
    # The hand template supplies which face each digit can reach. Assign thumb
    # and fingers to opposed patches within the narrow outer neck.
    pts=np.asarray([base[ids].mean(0) for ids in groups]);targets=shape.anchors(pts)
    def field(p):
        loc=p@inv[:,:3,:3].transpose(1,2)+inv[:,None,:3,3];return shape.distance(loc)
 else:
    from scene_contacts import field as voxel
    grid,lo,hi=voxel(xyz,out/(k+'-'+name+'-metric.npz'));geom=(tensor(grid)[None,None],tensor(lo),tensor(hi),Tt)
    def field(p):return sdf(p,geom)
    tri_norm=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]);area=np.linalg.norm(tri_norm,axis=1);rg=np.random.default_rng(14);idx=rg.choice(len(xyz),30000,p=area/area.sum());ab=rg.random((len(idx),2));ab[ab.sum(1)>1]=1-ab[ab.sum(1)>1];surf=xyz[idx,0]+(xyz[idx,1]-xyz[idx,0])*ab[:,:1]+(xyz[idx,2]-xyz[idx,0])*ab[:,1:]
    # A lateral approach pinches two opposing accessible side faces. Choose
    # patches near mid-height, clear of the support plane.
    tp=base[groups[0]].mean(0);other=base[groups[1]].mean(0)
    orient=np.sign((tp-other)@forward) or 1
    targets=[]
    for j in range(5):
        face=forward*orient*(1 if j==0 else -1)
        pr=(surf-c)@face;mask=pr>np.quantile(pr,.87);band=surf[mask]
        hz=max(np.quantile(V[:,2],.30),min(np.quantile(V[:,2],.80),c[2]+[.007,.012,.005,-.002,-.009][j]))
        axispos=.006 if j==0 else -.003+j*.002
        cost=abs(band[:,2]-hz)+.5*abs((band-c)@u-axispos);targets.append(band[np.argmin(cost)]+face*.0007)
    targets=np.asarray(targets)
 goalpos=tensor(targets)[None]@Tt[:,:3,:3].transpose(1,2)+Tt[:,None,:3,3]
 selected=[ids[np.argsort(np.linalg.norm(base[ids]-tar,axis=1))[:4]] for ids,tar in zip(groups,targets)]
 rim=np.array(selected);Tp=tensor(phase);Pw=tensor(near.astype(float));old=A.params().cpu().numpy();rel=A.rest[2].cpu().numpy().T@seed[:,js[2],:3,:3];el=euler(rel,'XYZ');old[:,5]=el[:,0];baseq=tensor(np.c_[old,el[:,1]]);q=baseq.detach().clone().requires_grad_()
 lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D);bone=h.rest[js[2],:3,3];bone=tensor(bone/np.linalg.norm(bone));native=A.rotations
 def bound(x):
    x=x.clamp(lo,hi);cl=x[:,:2];sh=x[:,2:5];sh=sh/(sh.norm(dim=1,keepdim=True)/(154.4*D)).clamp_min(1)
    return torch.cat([cl/(cl.norm(dim=1,keepdim=True)/(42.7*D)).clamp_min(1),project_shoulder(sh,bone,89.2*D),x[:,5:]],1)
 def rots(x):
    r=native(x[:,:26]);roll=torch.zeros_like(x[:,:3]);roll[:,1]=x[:,26];o=r.clone();o[:,2]=r[:,2]@rotation(roll);return o
 A.rotations=rots;caps=tensor(h.cap[js]*D);opt=torch.optim.Adam([q],lr=.014);ids=np.arange(N);own=tensor(normal(h,g)*sg);seedp=tensor(ideal[:,:5]);gw=tensor(des);phasew=Tp[:,None]
 # The pregrasp waypoint is lateral in the Worker's frame. The hold remains
 # registered to the moving object instead of being constrained to world right.
 mid=[A.ids[h.idx(side+'_'+f+'1')] for f in ['Index','Mid','Ring','Pinky']]
 basecent=tensor(np.broadcast_to(c,(N,3)).copy());posture=baseq.detach()
 for it in range(850):
    if it in (460,675,790):opt.param_groups[0]['lr']*=.46
    x=bound(q)
    if it%75==0:
      with torch.no_grad():
       cur,_=A.vertices(ids,x);dist=field(cur);critical=dist.topk(6,1,largest=False).indices.unique().cpu().numpy()
       # Refresh pad witnesses: use the nearest native skin vertices, rather than
       # treating the terminal bone origin as a point of contact.
       jj=int(min(end-1,b+35));cw=cur[jj].cpu().numpy();tar=goalpos[jj].cpu().numpy()
       if it>=150:rim=np.array([gg[np.argsort(np.linalg.norm(cw[gg]-zz,axis=1))[:5]] for gg,zz in zip(groups,tar)])
       cols=np.unique(np.r_[np.arange(5),rim.flatten(),critical,np.arange(0,len(A.dom),37)]);cf=A.coeff[:,cols].contiguous();patch=np.searchsorted(cols,rim)
    p,gg=A.vertices(ids,x,cf);W=gg[:,widx];palm=.45*W[:,:3,3]+.55*gg[:,mid,:3,3].mean(1)
    err=(p[:,patch,:]-goalpos[:,:,None,:]).norm(dim=3)
    gap=relu(err-.001);loss=1700*(gap.square().mean((1,2))*Tp).mean()+240*(gap*Tp[:,None,None]).square().amax()
    loss+=270*((p[:,:5]-seedp).square().sum(2)*(1-Tp[:,None])).mean()
    delta=relu(-.0008-field(p));loss+=2300*delta.amax(1).square().mean()+1400*delta.square().amax()
    dx=((palm-basecent)*own).sum(1);wx=((W[:,:3,3]-basecent)*own).sum(1)
    loss+=1400*(relu(.026-dx).square()*Pw).mean()+450*(relu(.014-wx).square()*Pw).mean()
    loss+=.10*(W[:,:3,:3]-gw[:,:3,:3]).square().mean()+2.5*(W[:,:3,3]-gw[:,:3,3]).square().mean()+.0012*(x-posture).square().mean()+.6*torch.diff(x,n=2,dim=0).square().mean()
    rr=rots(x);ww=W[:,:3,:3]
    for lag,col,wd in ((1,1,6.5),(15,2,67)):
       v=(rr[lag:]-rr[:-lag]).square().sum((-1,-2)).clamp_min(1e-10).sqrt();loss+=17*relu(v-2*2**.5*torch.sin(caps[:,col]*.477)).square().amax()
       v=(ww[lag:]-ww[:-lag]).square().sum((1,2)).clamp_min(1e-10).sqrt();loss+=14*relu(v-2*2**.5*np.sin(wd*D/2)).square().amax()
    opt.zero_grad();loss.backward();opt.step()
 local=d['local'];r=rots(bound(q)).detach().cpu().numpy();mask=np.clip((times:=I)-max(0,b-87),0,14)/14
 if end<N:mask*=np.clip(end+55-I,0,14)/14
 from joints import logrot,exp
 for i,j in enumerate(js):
    old=ref[:,j,:3,:3];local[:,j,:3,:3]=old@exp(logrot(old.swapaxes(1,2)@r[:,i])*mask[:,None])
 clock=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];metric,_=measure(h,local,clock);axes=evaluate(h,local);bad={i for i,z in enumerate(metric) if (z>h.cap[i]+.03).any()}|{h.idx(j) for j,z in axes.items() if z['max_excess_deg']>.08};restore(h,local,side,bad)
 dest=out/'fit'/ 'final'/k;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'worker.npz',**d);write(dest/'source.json',{**m,'worker':str(src/'final'/k/'worker.npz')});print('FIT',k,flush=True)
if __name__=='__main__':solve(*sys.argv[2:6])
