"""Fit a one-against-four grasp to the measured shaft cross sections in object space."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
RUN=ROOT.parent
sys.path[:0]=[str(RUN/'a1-joint-replan/code'),str(RUN/'a1-hoi-quality')]
from quality import ArmSkin, Human, tensor, torch
sys.path.insert(0,str(RUN/"a1-joint-replan/code"))
from joints import Rig, read, write, exp, logrot, measure
from replan import axis, D, euler
from humeral_bound import project_shoulder
from joint_axes import evaluate
from polish import restore
from contact import skin_points
from shoulder import humeral
from solve_hoi import rotation

def ramp(x):
    x=np.clip(x,0,1); return x*x*(3-2*x)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def geometry(key):
    base=RUN/'a1-joint-replan/final'/key
    ck=read(base/'verify.json')['contacts'][0];obj=RUN/'a1-hoi-quality'/key/'objects'/ck['object']
    T=np.load(obj/'field.npz')['T'];pts=np.unique(np.load(obj/'tri.npz')['tri'].reshape(-1,3),axis=0)
    return base,ck,T,pts
def shaft(pts,station):
    # The contact is on the shaft, away from the flower head, cap and ends.
    local=pts[np.abs(pts[:,1]-station)<.003]
    if len(local)<5:local=pts[np.argsort(abs(pts[:,1]-station))[:25]]
    lo,hi=np.quantile(local[:,[0,2]],[.02,.98],axis=0)
    return np.array([(lo[0]+hi[0])/2,station,(lo[1]+hi[1])/2]),(hi-lo)/2
def fit(key,version='pinch'):
    base,ck,T,pts=geometry(key);source=base/'worker.npz'
    side=ck['side'];b,e=ck['begin'],ck['end'];folder=ROOT/version/'final'/key
    folder.mkdir(parents=True,exist_ok=True);orig=dict(np.load(source));h=Rig(RUN);data=orig['local'];n=len(data);frames=np.arange(n)
    arm=ArmSkin(Human(),side,data,orig['world_transform'],True);grp=['Thumb','Index','Mid','Ring','Pinky']
    g0=h.fk(data,orig['world_transform']);tip=skin_points(RUN,side,g0);inv=np.linalg.inv(T);local=(tip-T[:,None,:3,3])@inv[:,:3,:3].transpose(0,2,1)
    at=np.median(local[b:e],axis=0);flower='flower' in key;anchor=np.median(at[:2,1]);order=1 if at[-1,1]>at[1,1] else -1
    spacing=np.array([.005,-.016,.001,.018,.034])*order
    anchor=np.clip(anchor,(-.17 if flower else -.058)-spacing.min(),(.060 if flower else .055)-spacing.max())
    # Across the long axis and parallel to the tabletop at initial contact.
    long=T[b,:3,1];normal=np.cross(long,[0,0,1]);normal/=np.linalg.norm(normal);normal=inv[b,:3,:3]@normal;normal[1]=0;normal/=np.linalg.norm(normal)
    if (at[0]-at[1])@normal<0:normal*=-1
    sections=[shaft(pts,float(y)) for y in anchor+spacing];target=[];close=[]
    for j,(c,r) in enumerate(sections):
        radius=1/np.linalg.norm(normal[[0,2]]/r.clip(.001));d=normal*(1 if j==0 else -1);target.append(c+d*radius);close.append(d)
    target=np.array(target);goal=tensor(target@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3]);S=tensor(T[:,:3,:3]);origin=tensor(T[:,None,:3,3]);cent=tensor(np.array([c for c,r in sections]));dirn=tensor(normal)
    sidev=1 if side=='R' else -1
    rr=h.rest[arm.js[2],:3,:3].T@data[:,arm.js[2],:3,:3];el=euler(rr,'XYZ');q0=arm.params().cpu().numpy();q0[:,5]=el[:,0];q0=tensor(np.c_[q0,el[:,1]])
    lb=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D)
    ub=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
    hum=tensor(h.rest[arm.js[2],:3,3]/np.linalg.norm(h.rest[arm.js[2],:3,3]));native=arm.rotations
    def bound(q):
        x=q.clamp(lb,ub);cl=x[:,:2];sh=project_shoulder(x[:,2:5],hum,89.5*D)
        return torch.cat([cl/(cl.norm(dim=1,keepdim=True)/(42.9*D)).clamp_min(1),sh/(sh.norm(dim=1,keepdim=True)/(154.7*D)).clamp_min(1),x[:,5:]],1)
    def rotations(x):
        r=native(x[:,:26]);z=torch.zeros_like(x[:,:3]);z[:,1]=x[:,26];return torch.cat([r[:,:2],(r[:,2]@rotation(z))[:,None],r[:,3:]],1)
    arm.rotations=rotations
    sel=[np.flatnonzero(arm.dom==h.idx(side+'_'+f+'3')) for f in grp];sets=[ids[np.linspace(0,len(ids)-1,19).astype(int)] for ids in sel];idx=np.r_[np.arange(5),np.concatenate(sets),np.arange(5,len(arm.dom),29)];coef=arm.coeff[:,idx].contiguous()
    # Coarse time knots couple adjacent frames. Ease the correction to zero outside the reach.
    stride=4;knots=np.unique(np.r_[frames[::stride],n-1]);offset=tensor(np.zeros((len(knots),27))).requires_grad_();u=np.interp(frames,knots,np.arange(len(knots)));ii=np.minimum(u.astype(int),len(knots)-2);ratio=tensor((u-ii)[:,None]);mix=tensor((ramp((frames-b+48)/44)*ramp((e+48-frames)/44))[:,None])
    wt=tensor((ramp((frames-b+18)/18)*ramp((e+15-frames)/15))[:,None,None]);table=read(RUN/'a1-layout'/key/'fit.json')['table_corners'][0][2]
    opt=torch.optim.Adam([offset],lr=.03);caps=tensor(h.cap[arm.js]*D)
    up0=inv[b,:3,:3]@np.array([0.,0.,1.]);up0[1]=0;up0/=np.linalg.norm(up0);up=tensor((T[:,:3,:3]@up0[:,None])[:,:,0])
    plane=version=='planes'
    exterior=version in ('exterior','planes')
    if exterior:
        previous=np.load(ROOT/'pinch/final'/key/'worker.npz')
        tmp=ArmSkin(Human(),side,previous['local'],orig['world_transform'],True)
        last=tmp.params().cpu().numpy();angles=euler(h.rest[arm.js[2],:3,:3].T@previous['local'][:,arm.js[2],:3,:3],'XYZ');last[:,5]=angles[:,0]
        initial=np.c_[last,angles[:,1]]-q0.cpu().numpy()
        with torch.no_grad():offset.copy_(tensor(initial[knots])/mix[knots].clamp_min(.15))
        opt.param_groups[0]['lr']=.009
    ymin=float(target[:,1].min()-.016);ymax=float(target[:,1].max()+.016)
    levels=np.linspace(ymin,ymax,48);cross=[shaft(pts,y) for y in levels];profile=tensor(np.array([[c[0],c[2],*r] for c,r in cross]))
    def interior(p):
        obj=(p-origin)@S;y=obj[:,:,1]
        v=((y-ymin)*(len(levels)-1)/(ymax-ymin)).clamp(0,len(levels)-1.001)
        ii=v.long();sec=profile[ii]+(v-ii)[:,:,None]*(profile[ii+1]-profile[ii])
        delta=obj[:,:,[0,2]]-sec[:,:,:2];rr=sec[:,:,2:].clamp_min(.001)
        radial=(delta/rr).norm(dim=2)
        return (1-radial)*rr.min(2).values*((y>=ymin)&(y<=ymax))
    up_local=np.cross(normal,[0,1,0]);up_local*=np.sign(up_local@up0)
    jaw_dirs=np.stack([normal,-normal,-normal,-normal,-normal])*.95+up_local*.31225
    jaw_dirs/=np.linalg.norm(jaw_dirs,axis=1,keepdims=True)
    if plane:
        actual=[]
        for (center,r),direction in zip(sections,jaw_dirs):
            # Tangency point of the support plane on the measured elliptic cross section.
            dx=direction[[0,2]];rr=r*r*dx/np.linalg.norm(r*dx);actual.append(center+np.array([rr[0],0,rr[1]]))
        target=np.array(actual);goal=tensor(target@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3])
        dom_groups=np.full(len(arm.dom),5)
        for j,name in enumerate(grp):dom_groups[np.isin(arm.dom,[h.idx(side+'_'+name+str(i)) for i in range(1,4)])]=j
        dirs=tensor(np.vstack([jaw_dirs,up_local]));ctr=tensor(target.mean(0))
        # Distance to the outward tangent plane, evaluated on all the skin samples of each anatomical group.
        def support(p,indices):
            obj=(p-origin)@S;y=obj[:,:,1];v=((y-ymin)*(len(levels)-1)/(ymax-ymin)).clamp(0,len(levels)-1.001);ix=v.long();sec=profile[ix]+(v-ix)[:,:,None]*(profile[ix+1]-profile[ix])
            nv=dirs[dom_groups[indices]][:,[0,2]];dist=((obj[:,:,[0,2]]-sec[:,:,:2])*nv).sum(2)-(sec[:,:,2:]*nv).norm(dim=2)
            return dist
    for it in range(1000 if plane else 850 if exterior else 680):
        if it in (310,495,600):opt.param_groups[0]['lr']*=.43
        q=bound(q0+mix*(offset[ii]*(1-ratio)+offset[ii+1]*ratio));p,g=arm.vertices(q=q,coef=coef)
        if exterior and it%32==0:
            with torch.no_grad():
                dense,_=arm.vertices(q=q.detach());inside=interior(dense)
                worst=inside.topk(10,dim=1).indices;lowest=dense[:,:,2].topk(4,dim=1,largest=False).indices
                parts=[worst,lowest]
                if plane:
                    ds=support(dense,np.arange(len(arm.dom)))
                    for group in range(6):
                        ids=np.flatnonzero(dom_groups==group)
                        if len(ids):parts.append(torch.as_tensor(ids,device=ds.device)[ds[:,ids].topk(min(5,len(ids)),dim=1,largest=False).indices])
                risk=np.unique(torch.cat(parts,1).cpu().numpy())
                idx=np.r_[np.arange(5),np.concatenate(sets),np.unique(np.r_[risk,np.arange(5,len(arm.dom),21)])];coef=arm.coeff[:,idx].contiguous()
            p,g=arm.vertices(q=q,coef=coef)
        patches=p[:,5:100].reshape(n,5,19,3);diff=patches-goal[:,:,None];gap=diff.square().sum(-1).min(2).values
        ls=2e4*(gap*wt[:,:,0]).mean()+1500*((p[:,:5]-goal).square()*wt).mean()
        if plane:
            dist=support(p,idx);power=torch.relu(-dist+.00035).square()
            ls=25000*(gap*wt[:,:,0]).mean()+1200*((p[:,:5]-goal).square()*wt).mean()
            for group in range(6):
                cols=np.flatnonzero(dom_groups[idx]==group)
                if len(cols):
                    if group==5: # the palm and wrist stay above the shaft
                        continue_mask=wt[:,0,0]
                    else:continue_mask=wt[:,0,0]
                    ls+=28000*(power[:,cols].amax(1)*continue_mask).mean()
            ls+=45000*torch.relu(table-.0002-p[:,:,2]).amax(1).square().mean()
        elif exterior:
            inside=torch.relu(interior(p)-.0004)
            ls+=100000*(inside.amax(1).square()*wt[:,0,0]).mean()+36000*inside.square().amax()+20000*inside.topk(8,dim=1).values.square().mean()
            ls+=45000*torch.relu(table-.0003-p[:,:,2]).amax(1).square().mean()
        # For each jaw reject skin going through to the far side of the shaft.
        rel=(patches.reshape(n,-1,3)-origin)@S;rad=(rel.reshape(n,5,19,3)-cent[None,:,None])@dirn;sg=tensor([1,-1,-1,-1,-1])
        ls+=6500*(torch.relu(.0002-rad*sg[None,:,None]).square()*wt).mean()
        ref=goal.mean(1);wrist=g[:,arm.ids[arm.js[3]],:3,3];knuckle=g[:,[arm.ids[arm.js[j]] for j in [7,10,13,16]],:3,3].mean(1)
        ls+=1300*((torch.relu(.042-((wrist-ref)*up).sum(-1)).square()+torch.relu(.025-((knuckle-ref)*up).sum(-1)).square())*wt[:,0,0]).mean()
        # Hands remain above the supporting desk at acquisition; a pen may later enter its holder.
        floor=torch.relu(table-.0005-p[:,:,2]);ls+=2200*floor.square().amax(1).mean()
        ls+=.045*(q-q0).square().mean()+1.8*offset.diff(n=2,dim=0).square().mean()
        ro=rotations(q)
        for lag,lim in [(1,1),(15,2)]:
            delta=(ro[lag:]-ro[:-lag]).square().sum((-1,-2)).clamp_min(1e-12).sqrt()
            excess=torch.relu(delta-2*np.sqrt(2)*torch.sin(caps[:,lim]*.48));ls+=8*excess.square().amax()+4*excess.square().mean()
        opt.zero_grad();ls.backward();opt.step()
    with torch.no_grad():
        q=bound(q0+mix*(offset[ii]*(1-ratio)+offset[ii+1]*ratio));r=rotations(q).cpu().numpy()
    out=dict(orig);l=out['local']=data.copy();l[:,arm.js,:3,:3]=r;unchanged=mix[:,0].cpu().numpy()==0;l[unchanged]=data[unchanged]
    t=np.load(RUN/'a1-recorded-camera/tasks'/key/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,l,t);ax=evaluate(h,l);bad={j for j,row in enumerate(sc) if np.any(row>h.cap[j]+.015)}|{h.idx(n) for n,r in ax.items() if r['max_excess_deg']>.05};restore(h,l,side,bad)
    np.savez_compressed(folder/'worker.npz',**out)
    cfg=dict(key=key,side=side,begin=b,end_exclusive=e,object=ck['object'],mesh_sha256=sha(RUN/'a1-hoi-quality'/key/'objects'/ck['object']/'tri.npz'),object_coordinates='registered rigid mesh; metres',axis=[0,1,0],thumb_outward=normal.tolist(),surface_targets_m=target.tolist(),digit_order=grp,source_worker_sha256=sha(source),iterations=1000 if plane else 850 if exterior else 680,exterior_pass=version,knot_stride_frames=stride,solver='pinch.py',output_sha256=sha(folder/'worker.npz'))
    write(folder/'pinch.json',cfg);print(key, 'done',ls.item(),flush=True)
if __name__=='__main__':
    fit(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'pinch')
