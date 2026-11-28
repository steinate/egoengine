"""Optimize a fixed native finger posture in shaft coordinates and carry it with whole-arm IK."""
from pinch import *
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from joints import geo
import shutil

def solve(k):
 base,c,T,pts=geometry(k);s=c['side'];b,e=c['begin'],c['end'];h=Rig(RUN);src=dict(np.load(base/'worker.npz'));initial=dict(np.load(ROOT/'pinch/final'/k/'worker.npz'));cfg=read(ROOT/'pinch/final'/k/'pinch.json')
 ref=np.arange(b+7,e-5,max(1,(e-b)//12));A=len(ref);arm=ArmSkin(Human(),s,initial['local'][ref],initial['world_transform'],True);q0=arm.params().detach();_,g=arm.vertices(q=q0,coef=arm.coeff[:,:5]);w=g[:,arm.ids[arm.js[3]]].detach();wr=tensor(np.linalg.inv(T[ref]))@w
 origrot=wr[:,:3,:3];ori=wr[:,:3,3];fg=tensor([0.]*17).repeat(A,1).requires_grad_();delta=tensor(np.zeros((A,6))).requires_grad_();opt=torch.optim.Adam([fg,delta],lr=.028)
 groups=cfg['digit_order'];normal=np.array(cfg['thumb_outward']);up=np.cross(normal,[0,1,0]);up*=np.sign((T[b,:3,:3]@up)[2]);targets=np.array(cfg['surface_targets_m']);ys=targets[:,1];center=np.array([shaft(pts,y)[0] for y in ys]);rv=np.array([shaft(pts,y)[1] for y in ys]);angles=np.array([.20,.25,.23,.22,.2]);nj=np.vstack([normal]*5)*np.array([1,-1,-1,-1,-1])[:,None]*np.cos(angles)[:,None]+up*np.sin(angles)[:,None]
 for j in range(5):targets[j,[0,2]]=center[j,[0,2]]+(rv[j]**2*nj[j,[0,2]])/np.linalg.norm(rv[j]*nj[j,[0,2]])
 dom=arm.dom;group=np.full(len(dom),5)
 for j,f in enumerate(groups):group[np.isin(dom,[h.idx(s+'_'+f+str(t)) for t in [1,2,3]])]=j
 grid=np.linspace(ys.min()-.018,ys.max()+.018,71);tab=tensor(np.stack([np.r_[shaft(pts,y)[0][[0,2]],shaft(pts,y)[1]] for y in grid]));nr=tensor(np.vstack([nj,up]));tg=tensor(targets);tips=[np.flatnonzero(dom==h.idx(s+'_'+f+'3')) for f in groups]
 low=tensor(np.r_[[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4)]*D);high=tensor(np.r_[[55,69,82,100,82],np.tile([20,94,100],4)]*D)
 def evaluate_template():
    fingers=(q0[:,9:]+fg).clamp(low,high);p,_=arm.vertices(q=torch.cat([q0[:,:9],fingers],1));ro=rotation(delta[:,:3])@origrot;po=ori+delta[:,3:]*.095
    local=(p-w[:,None,:3,3])@w[:,:3,:3];obj=local@ro.transpose(1,2)+po[:,None,:]
    y=obj[:,:,1];ix=((y-grid[0])/(grid[-1]-grid[0])*(len(grid)-1)).clamp(0,len(grid)-1.001);idx=ix.long();sec=tab[idx]+(ix-idx)[:,:,None]*(tab[idx+1]-tab[idx])
    cross=obj[:,:,[0,2]]-sec[:,:,:2];radius=sec[:,:,2:].clamp_min(.001)
    plane=(cross*nr[group][:,[0,2]]).sum(2)-(radius*nr[group][:,[0,2]]).norm(dim=2)
    inward=torch.relu((1-(cross/radius).norm(dim=2))*radius.min(dim=2).values+.00025)
    bounds=(y>=grid[0])&(y<=grid[-1]);inward=inward*bounds
    ds=[]
    for j,ids in enumerate(tips):
        d=obj[:,ids]-tg[j];dv=d[:,:,[0,2]].square().sum(2)+torch.relu(abs(d[:,:,1])-.013).square()+.015*d[:,:,1].square();ds.append(dv.min(1).values)
    diff=torch.stack(ds,1)
    plane_cost=torch.stack([torch.relu(.0002-plane[:,group==j]).amax(1).square() for j in range(6)],1)
    loss=140000*diff.mean(1)+20000*diff.amax(1)+6500*plane_cost.mean(1)+260000*inward.amax(1).square()+55000*inward.topk(8,dim=1).values.square().mean(1)+.006*fg.square().mean(1)
    # Limit the descent of all five distal patches on the original support at grasp onset.
    fit=read_fit;wp=obj@tensor(T[b,:3,:3]).T+tensor(T[b,:3,3]);loss+=75000*torch.relu(fit-wp[:,:,2]+.0002).amax(1).square()
    return loss,ro,po,fingers,diff,inward
 # Initialize alternate attempts using the corresponding feasible pinch on the other native hand.
 other=k.replace('left_arm','right_arm') if s=='L' else k.replace('right_arm','left_arm')
 prior=ROOT/'canonical_final/final'/other/'pinch.json';donor=read(prior);opp='R' if s=='L' else 'L';src_d=dict(np.load(RUN/'a1-joint-replan/final'/other/'worker.npz'));donor_pose=src_d['local'][:1].copy();donor_digits=[h.idx(opp+'_'+n+str(i)) for n in groups for i in (1,2,3)];donor_pose[:,donor_digits,:3,:3]=np.array(donor['native_finger_rotations'])
 mirror=ArmSkin(Human(),opp,donor_pose,src_d['world_transform'],True).params()[0,9:]
 with torch.no_grad():
    fg[::2].copy_(mirror-q0[::2,9:])
    pbase,gb=arm.vertices(q=torch.cat([q0[:,:9],(q0[:,9:]+fg).clamp(low,high)],1))
    loc=((pbase-w[:,None,:3,3])@w[:,:3,:3]).cpu().numpy()
    pe=np.stack([loc[:,ids].mean(1) for ids in tips],1)
    for a in range(A):
        jaw=targets.copy()+nj*.006
        pl=pe[a];P=pl-pl.mean(0);Q=jaw-jaw.mean(0);uu,_,vv=np.linalg.svd(P.T@Q);Z=np.eye(3);Z[2,2]=np.linalg.det(vv.T@uu.T);r0=vv.T@Z@uu.T;to=jaw.mean(0)-r0@pl.mean(0)
        if a%3:
            delta[a,:3].copy_(tensor(logrot(r0@origrot[a].cpu().numpy().T)));delta[a,3:].copy_(tensor((to-ori[a].cpu().numpy())/.095))
 read_fit=read(RUN/'a1-layout'/k/'fit.json')['table_corners'][0][2]
 for i in range(1150):
    if i in (360,650,840):opt.param_groups[0]['lr']*=.4
    loss,*_=evaluate_template();opt.zero_grad();loss.sum().backward();opt.step()
 with torch.no_grad():
    loss,ro,po,f,diff,inside=evaluate_template();H=np.tile(np.eye(4),(A,1,1));H[:,:3,:3]=ro.cpu().numpy();H[:,:3,3]=po.cpu().numpy();fr=arm.rotations(torch.cat([q0[:,:9],f],1))[:,4:].cpu().numpy();ranking=np.argsort(loss.cpu().numpy());print(k,'static',[(int(j),np.round(diff[j].sqrt().cpu().numpy()*1000,1).tolist(),round(float(inside[j].max())*1000,1)) for j in ranking[:3]],flush=True)
 best=None
 for j in ranking[:7]:
    d,rank=carry(h,src,initial,T,H[j],fr[j],s,b,e,targets.mean(0),k)
    val=rank+float(loss[j])*.25
    if best is None or val<best[0]:best=(val,d,j,rank)
 _,d,j,rank=best;dst=ROOT/'second_final/final'/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);cfg.update(solver='template2.py',canonical_hand_to_object=H[j].tolist(),native_finger_rotations=fr[j].tolist(),surface_targets_m=targets.tolist(),template_source_frame=int(ref[j]),output_sha256=sha(dst/'worker.npz'),arm_fit_cost=rank);write(dst/'pinch.json',cfg);print(k,'arm fit',rank,flush=True)
def carry(h,src,init,T,H,f,s,b,e,center,k):
 l=init['local'];g=h.fk(l,src['world_transform']);js=[h.idx(s+'_'+j) for j in ('Clavicle','Upperarm','Forearm','Hand')];rest=h.rest[js,:3,:3];parent=g[:,h.parents[js[0]]];link=l[:,js][:,:,:3,3];N=len(l);I=np.arange(N);old=g[:,js[-1]];mix=ramp((I-b+55)/51)*ramp((e+57-I)/53)
 aim=T@H;off=np.linalg.solve(H[:3,:3],center-H[:3,3]);oldpoint=old[:,:3,3]+old[:,:3,:3]@off;goal=(1-mix[:,None])*oldpoint+mix[:,None]*(aim[:,:3,3]+aim[:,:3,:3]@off)
 target=exp(logrot(aim[:,:3,:3]@old[:,:3,:3].transpose(0,2,1))*mix[:,None])@old[:,:3,:3];bone=h.rest[js[2],:3,3].copy();bone/=np.linalg.norm(bone);rr=rest.transpose(0,2,1)@l[:,js,:3,:3];q=np.c_[euler(rr[:,0],'XZY')[:,:2],logrot(rr[:,1]),euler(rr[:,2],'XYZ')[:,:2],euler(rr[:,3],'YXZ')]
 lo=np.array([-10,-24,-155,-155,-155,3,-81,-45,-21,-41])*D;hi=np.array([38,24,155,155,155,143,81,45,21,41])*D;eye=np.eye(10)
 def mats(q):return np.stack([axis(0,q[:,0])@axis(2,q[:,1]),exp(q[:,2:5]),axis(0,q[:,5])@axis(1,q[:,6]),axis(1,q[:,7])@axis(0,q[:,8])@axis(2,q[:,9])],1)
 def residual(q):
    m=mats(q);r=parent[:,:3,:3];p=parent[:,:3,3]
    for a in range(4):p=p+(r@link[:,a,:,None])[:,:,0];r=r@rest[a]@m[:,a]
    sh=Rotation.from_matrix(m[:,1]).as_quat();tw=abs((2*np.arctan2(sh[:,:3]@bone,sh[:,3])+np.pi)%(2*np.pi)-np.pi)
    return np.c_[(p+r@off-goal)*2.5,(r-target).reshape(N,9)*.11,np.maximum(tw-89.3*D,0),np.maximum(np.linalg.norm(q[:,2:5],axis=1)-154.7*D,0),np.maximum(np.linalg.norm(q[:,:2],axis=1)-42.8*D,0)]
 for it in range(86):
    prior=gaussian_filter1d(q,2.0,axis=0,mode='nearest');v=residual(q);jac=np.stack([(residual(q+t*.00005)-v)/.00005 for t in eye],2);jt=jac.transpose(0,2,1);grad=(jt@v[:,:,None])[:,:,0]+.0007*(q-prior);mat=jt@jac+eye*.00075;block=((q<lo+.00004)&(grad>0))|((q>hi-.00004)&(grad<0));mat*=~(block[:,:,None]|block[:,None,:]);mat+=eye*block[:,None,:];dq=np.linalg.solve(mat,(-grad*~block)[:,:,None])[:,:,0];q=(q+.85*dq/np.maximum(1,abs(dq).max(1)/.15)[:,None]).clip(lo,hi)
 d=dict(src);ll=d['local']=l.copy();ll[:,js,:3,:3]=rest@mats(q);digits=[h.idx(s+'_'+name+str(i)) for name in ['Thumb','Index','Mid','Ring','Pinky'] for i in (1,2,3)]
 ll[:,digits,:3,:3]=exp(logrot(f[None]@l[:,digits,:3,:3].transpose(0,1,3,2))*mix[:,None,None])@l[:,digits,:3,:3];ll[mix==0]=src['local'][mix==0]
 t=np.load(RUN/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,ll,t);bad=set(np.flatnonzero((sc>h.cap+.02).any(1)))|{h.idx(n) for n,m in evaluate(h,ll).items() if m['max_excess_deg']>.06};restore(h,ll,s,bad)
 G=h.fk(ll,d['world_transform'])[:,js[-1]];travel=np.linalg.norm(G[b:e,:3,3]+G[b:e,:3,:3]@off-goal[b:e],axis=1)*1000;angle=geo(G[b:e,:3,:3]@target[b:e].transpose(0,2,1));return d,float(np.quantile(travel,.95)+np.quantile(angle,.95)*.5+.015*np.max(travel))
if __name__=='__main__':solve(sys.argv[1])
