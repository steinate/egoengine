"""Fit native hand and wrist to an identified grasp region in moving object coordinates."""
from feature import inputs,model
from refit import *
from quality import table_distance
from scipy.ndimage import gaussian_filter1d
from joints import exp,logrot
def fit(k,variant):
    name,s,(m,d,h,G,event,b,end,tri,T,_,u)=inputs(k);F=model(k,tri,T,b);I=np.arange(len(G));N=len(I);J0=d['local'].copy();version='pour-'+variant;dst=out/version/'final'/k;dst.mkdir(parents=True,exist_ok=True)
    parent={'finish':'base','fine':'finish','lock':'fine'}.get(variant)
    if variant.startswith('wine'):d=dict(np.load(out/('pour-seed-'+variant)/'final'/k/'worker.npz'))
    if parent:d=dict(np.load(out/('pour-'+parent)/'final'/k/'worker.npz'))
    A=ArmSkin(Human(),s,d['local'],d['world_transform'],True);J=A.js;native=A.rotations
    p0=A.params();r=A.rest[2].cpu().numpy().T@d['local'][:,J[2],:3,:3];el=euler(r,'XYZ');p0[:,5]=tensor(el[:,0]);q0=torch.cat([p0,tensor(el[:,1:2])],1)
    def raw(q):
        mat=native(q[:,:26]);v=torch.zeros_like(q[:,:3]);v[:,1]=q[:,26];rr=mat.clone();rr[:,2]=mat[:,2]@rotation(v);return rr
    fix=A.body[:,J,:3,:3]@raw(q0).transpose(-1,-2);A.rotations=lambda q:fix@raw(q)
    lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
    bone=tensor(h.rest[J[2],:3,3]/np.linalg.norm(h.rest[J[2],:3,3]));caps=tensor(h.cap[J]*D)
    def bound(q):
        x=q.clamp(lo,hi);sh=x[:,2:5];sh=sh/(sh.norm(dim=1,keepdim=True)/(154.6*D)).clamp_min(1);cl=x[:,:2];return torch.cat([cl/(cl.norm(dim=1,keepdim=True)/(42.7*D)).clamp_min(1),project_shoulder(sh,bone,89.1*D),x[:,5:]],1)
    O=T@np.linalg.inv(T[b]);tt=tensor(O);grid=(tensor(F['grid'])[None,None],tensor(F['lo']),tensor(F['hi']),tt)
    center=F['center'];z0=float(F['z0']);z1=float(F['z1']);height=z1-z0;mid=(z0+z1)/2;direction=F['dirs'];prof=F['profile'];zs=F['z']
    groups=[np.flatnonzero(np.isin(A.dom,J[4+i*3:7+i*3])) for i in range(5)]
    with torch.no_grad():
        P,g=A.vertices();loc=((P-tt[:,None,:3,3])@tt[:,:3,:3]).cpu().numpy();oldW=g[:,A.ids[J[3]]].detach()
    # Use the native thumb-versus-finger direction to choose an opposed wrap.
    p=loc[b+8];v=p[groups[0]].mean(0)-np.mean([p[j].mean(0) for j in groups[1:]],0);angle=np.arctan2(v[1],v[0])
    if variant=='plus':angle+=np.deg2rad(62)
    if variant=='minus':angle-=np.deg2rad(62)
    if parent:
        disk=np.load(out/('pour-'+parent)/'final'/k/'grip.npz');angle=float(disk['angle'])
    heights=np.array([.52,.83,.61,.39,.18]);order=1 if s=='R' else -1
    theta=angle+np.deg2rad(np.array([0,146,166,185,201])*order)
    tar=[];rays=[]
    for alpha,a in zip(heights,theta):
        z=z0+alpha*height;idx=abs(zs-z).argmin();v=np.array([np.cos(a),np.sin(a)]);dots=direction@v;rad=np.min(prof[idx,dots>.05]/dots[dots>.05]);tar.append(np.r_[F['centers'][idx]+v*(rad+.00055),z]);rays.append(v)
    goals=tensor(np.array(tar));rays=tensor(np.array(rays));tpos=goals[None]@tt[:,:3,:3].transpose(1,2)+tt[:,None,:3,3]
    win=smooth((I-max(0,b-48))/max(1,min(b,48)-3))*(smooth((end+32-I)/32) if end<N else 1);W=tensor(win);active=tensor(smooth((I-max(b-76,0))/16)*(smooth((end+51-I)/15) if end<N else 1))[:,None]
    hold=tensor((I>=b)&(I<end));dirs=tensor(direction);prof=tensor(prof);cent=tensor(F['centers']);h0=float(zs[0]);dz=float(np.diff(zs).mean());fit0=read(Path(m['layout'])/'fit.json')
    # Material reference coordinates let the fingers follow the recorded tilt.
    def rel(P):return (P-tt[:,None,:3,3])@tt[:,:3,:3]
    def getwall(p):
        z=p[:,:,2];t=((z-h0)/dz).clamp(0,len(zs)-1.001);idx=t.long();frac=t-idx;cc=cent[idx]+(cent[idx+1]-cent[idx])*frac[:,:,None]
        xy=p[:,:,:2]-cc
        # Select local support planes lookup by bearing; search adjacent normals
        # as a rectangular grip need not have a circular section.
        bearing=torch.atan2(xy[:,:,1],xy[:,:,0]);j=torch.round(bearing*len(direction)/(2*np.pi)).long()
        offsets=torch.arange(-13,14,3,device=j.device);ix=(j[:,:,None]+offsets)%len(direction);rad=prof[idx[:,:,None],ix]*(1-frac[:,:,None])+prof[idx[:,:,None]+1,ix]*frac[:,:,None]
        return ((xy[:,:,None,:]*dirs[ix]).sum(-1)-rad).amax(2),xy
    delta=torch.zeros_like(q0).requires_grad_();opt=torch.optim.Adam([delta],lr=.009 if not parent else .0037);lim=range(1000 if not parent else 900);wrist=A.ids[J[3]]
    def values():return q0+(bound(q0+delta)-q0)*active
    for it in lim:
        if it in (490,730,875):opt.param_groups[0]['lr']*=.48
        q=values()
        if it%45==0:
            with torch.no_grad():
                pp,_=A.vertices(I,q);dep=sdf(pp,grid);table=table_distance(pp,fit0);critical=np.unique(np.r_[dep.topk(10,1,largest=False).indices.unique().cpu(),table.topk(4,1,largest=False).indices.unique().cpu()]);cols=np.unique(np.concatenate([critical,np.arange(0,len(A.dom),23)]+[g[::2] for g in groups]));cf=A.coeff[:,cols].contiguous();parts=[np.flatnonzero(np.isin(cols,g)) for g in groups]
        pp,gg=A.vertices(I,q,cf);pos=rel(pp);sd=sdf(pp,grid);tab=table_distance(pp,fit0);wall,xy=getwall(pos);errs=[];desired=[]
        for j,ii in enumerate(parts):
            height_error=relu(z0+.001-pos[:,ii,2])+relu(pos[:,ii,2]-z1+.001)
            face=(xy[:,ii]*rays[j]).sum(2)/xy[:,ii].norm(dim=2).clamp_min(.001)
            reach=(wall[:,ii]-.0005).abs()+height_error+relu(.72-face)*.027
            errs.append(reach.topk(5,1,largest=False).values.mean(1));desired.append((pp[:,ii]-tpos[:,j,None]).norm(dim=2).topk(4,1,largest=False).values.mean(1))
        er=torch.stack(errs,1);ds=torch.stack(desired,1);w=gg[:,wrist];pen=relu(-.00025-sd.amin(1));floor=relu(.0003-tab.amin(1))
        wrap=torch.maximum(er[:,0],er[:,1:].topk(2,largest=False).values.mean(1))
        gain=1 if not parent else .25
        loss=2400*gain*(ds.square().mean(1)*W).mean()+11000*((relu(wrap-.00065)*W).square()).mean()+380*(relu(wrap-.0015)*W).square().amax()+18000*pen.square().mean()+1300*pen.topk(8).values.square().mean()+11000*floor.square().mean()+400*floor.square().amax()
        loss+=.7*torch.diff(q,n=2,dim=0).square().mean()+.004*(q-q0).square().mean()+.015*(w[:,:3,:3]-oldW[:,:3,:3]).square().mean()
        rr=A.rotations(q)
        for lag,col,wd in ((1,1,6.3),(15,2,65)):
            v=(rr[lag:]-rr[:-lag]).square().sum((-1,-2)).clamp_min(1e-10).sqrt();sw=(w[lag:,:3,:3]-w[:-lag,:3,:3]).square().sum((1,2)).clamp_min(1e-10).sqrt();loss+=17*relu(v-2*2**.5*torch.sin(caps[:,col]*.47)).square().amax()+20*relu(sw-2*2**.5*np.sin(wd*D/2)).square().amax()
        opt.zero_grad();loss.backward();opt.step()
        if it%250==0:print(k,it,'wrap p95 and peak inside mm',round(float(wrap[b:end].quantile(.95))*1000,1),round(float(pen.max())*1000,1),flush=True)
    l=d['local'];rr=A.rotations(values()).detach().cpu().numpy();l[:,J,:3,:3]=rr;t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,l,t);ax=evaluate(h,l);bad={i for i,x in enumerate(sc) if (x>h.cap[i]+.03).any()}|{h.idx(z) for z,x in ax.items() if x['max_excess_deg']>.08};restore(h,l,s,bad)
    np.savez_compressed(dst/'worker.npz',**d);np.savez(dst/'grip.npz',angle=angle,targets=np.asarray(tar));write(dst/'source.json',{**m,'worker':str(src/'final'/k/'worker.npz')})
if __name__=='__main__':fit(*sys.argv[2:4])
