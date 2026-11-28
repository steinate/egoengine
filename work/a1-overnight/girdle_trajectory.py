"""Optimize the clavicle and arm together over the full timeline with fixed loaded hands and native skin weights."""
from anatomic_elbow import *
from skin_branches import aggregate_skin,descendant_groups
import sys
sys.path.insert(0,str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'))
import torch
from torch.nn import functional as F
from scipy.special import softmax
V='overnight_girdle_trajectory'

def project(x,G,world,s,natural=False,body_weight=None,polish=False,forced_shift=None,steps=365,sightline=None):
    n=len(x);u,e,w=[names.index(s+'_'+j) for j in ('Upperarm','Forearm','Hand')]
    cl=int(prior['parents'][u]);joints=[cl,u,e,w];sp=int(prior['parents'][cl]);fore=mesh_model(s,'forearm')
    xyz=lambda j:G[:,j,:3,3];C,O,E,W=map(xyz,joints);rest=prior['rest'][joints,:3,:3]
    def ten(a):return torch.as_tensor(np.asarray(a),device='cuda',dtype=torch.float32)
    def unit0(a):return F.normalize(a,dim=-1,eps=1e-8)
    def apply(R,v):return (R@v[...,None])[...,0]
    def skew(v):
        i,j,k=v.unbind(-1);z=i*0
        return torch.stack((z,-k,j,k,z,-i,-j,i,z),-1).reshape(*v.shape[:-1],3,3)
    eye=torch.eye(3,device='cuda')
    def exp(v):
        K=skew(v);d=torch.linalg.norm(v,dim=-1)[...,None,None]
        return eye+torch.sinc(d/np.pi)*K+.5*torch.sinc(d/(2*np.pi))**2*(K@K)
    def align(a,b):
        K=skew(torch.cross(a,b,dim=-1));return eye+K+(K@K)/(1+(a*b).sum(-1)[...,None,None]).clamp_min(1e-5)
    def ang(r): # atan2 is well behaved near both rest and the upper angle limits.
        s=torch.stack([r[...,2,1]-r[...,1,2],r[...,0,2]-r[...,2,0],r[...,1,0]-r[...,0,1]],-1)
        return torch.atan2(torch.linalg.norm(s,dim=-1)*.5,(r.diagonal(dim1=-1,dim2=-2).sum(-1)-1)*.5)
    # Include high-risk vertices from every third source frame as well as samples across the sleeve.
    probe=fore.toarray().reshape(fore.shape[0],len(names),4)
    choices=set(np.linspace(0,len(probe)-1,64,dtype=int).tolist())
    for g in G[::3]:
        pt=fore@g[:,:3,:].transpose(0,2,1).reshape(-1,3);d=distance(pt,g[spine]);choices.update(np.argsort(d)[:5].tolist())
    if sightline is not None:choices.update(np.linspace(0,len(probe)-1,220,dtype=int))
    coef=probe[sorted(choices)];flat=coef.reshape(len(coef),-1);groups=descendant_groups(prior['parents'],u,e,w);groups.append([j for j in range(len(names)) if j==cl])
    def skin_coeff(f):
        local=[aggregate_skin(coef,G[f],group,j) for group,j in zip(groups,[u,e,cl])]
        global0=flat@G[f,:,:3,:].transpose(0,2,1).reshape(-1,3)
        return [global0-sum(p[1] for p in local),*[p[2] for p in local]]
    arrays=list(zip(*[skin_coeff(f) for f in range(n)]));base,lu,le,lc=[ten(np.stack(p)) for p in arrays]
    wu,we,wc=[ten(coef[:,group,3].sum(1))[None,:,None] for group in groups]
    Gc,Gu,Ge,Gw=[ten(G[:,j,:3,:3]) for j in joints];parent=ten(G[:,sp,:3,:3]);C,O,E,W=map(ten,(C,O,E,W));d0=unit0(W-O);u0=unit0(E-O);f0=unit0(W-E)
    oldPole=unit0(u0-d0*(u0*d0).sum(-1,keepdim=True));l=torch.linalg.norm(E-O,dim=-1);m=torch.linalg.norm(W-E,dim=-1)
    wr0=W.clone();zc=ten(G[:,spine,:3,3]);Rch=ten(G[:,spine,:3,:3]@shape['chest'].T);levels=ten(shape['z']);envelope=ten(shape['support']);normals0=ten(normals)
    rr=ten(rest).transpose(-1,-2);lim=ten(np.deg2rad([limits(names[j])[0] for j in joints]));inter=ten(np.deg2rad([3,4.0,4.5,5.]))
    move=body_weight is not None
    stance=torch.zeros(3,device='cuda',requires_grad=move)
    transient=ten(1-np.asarray(body_weight))[:,None] if move else 0.
    def shift_world():
        if forced_shift is not None:return ten(forced_shift)
        return torch.tanh(stance)*ten([.125,.125,.095])
    def eval_pose(param):
        shift=shift_world()
        targetW=W+transient*shift
        Rc=exp(param[:,:3]);cc=Rc@Gc;o=C+shift+apply(Rc,O-C);d=unit0(targetW-o);D=torch.linalg.norm(targetW-o,dim=-1)
        length=torch.minimum((l+m-1e-5),torch.maximum(abs(l-m)+1e-5,D));armW=o+d*length[:,None];along=(l*l-m*m+length*length)/(2*length);alt=torch.sqrt((l*l-along*along).clamp_min(1e-10))
        pole=apply(exp(d*param[:,3:4]),apply(align(d0,d),oldPole));el=o+d*along[:,None]+pole*alt[:,None];newU=unit0(el-o);newF=unit0(armW-el)
        ru=exp(newU*param[:,4:5])@align(u0,newU);re=exp(newF*param[:,5:6])@align(f0,newF)
        A=ru@Gu;B=re@Ge
        mats=torch.stack((parent.transpose(1,2)@cc,cc.transpose(1,2)@A,A.transpose(1,2)@B,B.transpose(1,2)@Gw),dim=1)
        P=base+lu@A.transpose(1,2)+wu*o[:,None]+le@B.transpose(1,2)+we*el[:,None]+lc@cc.transpose(1,2)+wc*C[:,None]
        P+=shift*(1-wu-we)
        chest=(P-zc[:,None]-shift)@Rch;ht=((chest[...,2]-levels[0])/(levels[1]-levels[0])).clamp(0,len(levels)-1.001);low=ht.long();frac=(ht-low)[...,None]
        bounds=envelope[low]*(1-frac)+envelope[low+1]*frac
        clearance=torch.maximum((chest[...,:2]@normals0.T-bounds).amax(-1),torch.maximum(levels[0]-chest[...,2],chest[...,2]-levels[-1])).amin(-1)
        return mats,clearance,torch.linalg.norm(armW-targetW,dim=1),el,o,P
    right=G[:,names.index('R_Upperarm'),:3,3]-G[:,names.index('L_Upperarm'),:3,3];right[:,2]=0;outward=ten(right/np.maximum(np.linalg.norm(right,axis=1,keepdims=True),1.e-8))*(1 if s=='R' else -1)
    p0=np.zeros((n,6))
    if natural and not polish:
        # Place the elbow on the outward/downward half of the bending circle before optimizing twist.
        D=(wr0-O);D=unit0(D);pref=unit0(.8*outward+ten([0.,0.,-1.4]));pref=unit0(pref-D*(pref*D).sum(-1,keepdim=True))
        p0[:,3]=np.unwrap(torch.atan2((torch.cross(oldPole,pref,dim=1)*D).sum(1),(oldPole*pref).sum(1)).cpu().numpy())
        p0[:,3]=gaussian_filter1d(p0[:,3],1)
    p=torch.tensor(p0,device='cuda',dtype=torch.float32,requires_grad=True);opt=torch.optim.Adam([p,stance] if move else [p],lr=.019);best=None
    for it in range(steps):
        mats,clear,drift,elbow,shoulder,surface=eval_pose(p);tot=ang(rr@mats);step=ang(mats[:-1].transpose(-1,-2)@mats[1:])
        angleerr=F.relu(tot-lim+.024)*180/np.pi;collision=F.relu(.001-clear)*1000;dist=drift*1000
        # The worst frames are explicitly represented, including discontinuities close to terminal withdrawal.
        def averaged_peak(z):
            h=z.reshape(-1);return h.square().mean()+.42*torch.topk(h.square(),max(1,len(h)//25)).values.mean()
        loss=(55 if polish else 5)*averaged_peak(angleerr)+1.4*averaged_peak(collision)+20*averaged_peak(dist)+.63*averaged_peak(F.relu(step-inter)*180/np.pi)
        loss+=.10*p.square().mean()+70*(p[1:]-p[:-1]).square().mean()+330*(p[:-2]+p[2:]-2*p[1:-1]).square().mean()+2200*F.relu(torch.linalg.norm(p[:,:3],dim=1)-.52).square().mean()
        anatomy=0.
        if natural:
            over=F.relu(elbow[:,2]-torch.minimum(shoulder[:,2]-.045,W[:,2]+.055))*1000
            medial=F.relu(.060-((elbow-zc-shift_world())*outward).sum(1))*1000
            shrug=F.relu(ang(rr[0]@mats[:,0])-np.deg2rad(28))*180/np.pi
            posture=.35*averaged_peak(over)+.25*averaged_peak(medial)+.40*averaged_peak(shrug)
            loss+=(.30 if polish else 1.)*posture+580*shift_world().square().sum()
            if polish:loss+=8*angleerr.square().amax()+.45*F.relu(-2-clear*1000).square().amax()
            anatomy=.65*float(over.max())+.4*float(medial.max())+.17*float(shrug.max())
        view_metric=0.
        if sightline is not None:
            view_loss,margin=sightline(surface);loss+=1.75*view_loss;view_metric=float(view_loss.detach().sqrt())
        if it%8==0 or it==steps-1:
            rank=3*view_metric+anatomy+4*max(float(angleerr.max())-1.5,0)+2*max(float(collision.max())-7,0)+15*float(dist.max())+.15*float(loss)+.02*float(step.max()*180/np.pi)
            if best is None or rank<best[0]:best=rank,mats.detach().cpu().numpy(),p.detach().cpu().numpy().copy(),shift_world().detach().cpu().numpy().copy()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p],55);opt.step()
        if it==int(steps*.63):opt.param_groups[0]['lr']=.008
    _,mats,params,shift=best;x[:,joints,:3,:3]=mats
    if move:
        root=int(np.flatnonzero(prior['parents']<0)[0])
        local_shift=np.linalg.solve(world[:3,:3],shift) if world.ndim==2 else np.linalg.solve(world[:,:3,:3],np.broadcast_to(shift,(n,3))[...,None])[...,0]
        x[:,root,:3,3]+=local_shift
    actual=fk(x,prior['parents'],world);miss=np.linalg.norm(actual[:,w,:3,3]-G[:,w,:3,3]-(1-np.asarray(body_weight))[:,None]*shift if move else actual[:,w,:3,3]-G[:,w,:3,3],axis=1)*1000
    bounds=clearance([fore],actual,s)[0]
    diagnostics={}
    if sightline is not None:
        with torch.no_grad():
            _,mm=sightline(eval_pose(ten(params))[-1]);diagnostics['min_ray_clearance_mm']=round(float(mm.min())*1000,2)
    return dict(**diagnostics,stance_translation_m=shift.tolist(),max_wrist_error_mm=float(miss.max()),minimum_forearm_clearance_mm=float(bounds.min()),parameters_rad=params.tolist())
def fit(k,parent,natural=False,movable=False,polish=False):
    result_variant="overnight_table_polish" if polish else "overnight_table_stance" if movable else "overnight_low_elbow" if natural else V
    src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();geom=summarize(k,parent);record={}
    for s in 'LR':
        g=fk(x,prior['parents'],z['world_transform']);smax=max(np.rad2deg(R.from_matrix(prior['rest'][j,:3,:3].T@x[:,j,:3,:3]).magnitude()).max()-limits(names[j])[0] for j,n in enumerate(names) if n in [s+'_'+t for t in ('Clavicle','Upperarm','Forearm','Hand')])
        active=any(e['side'][0].upper()==s for e in specs[k]['windows'])
        weight=None
        if movable:
            active_sides={e['side'][0].upper() for e in specs[k]['windows']}
            if s not in active_sides:continue
            if len(active_sides)!=1:raise ValueError('joint stance must incorporate both loaded hands')
            from lock import ease
            fr=np.arange(len(x));weight=np.zeros(len(x))
            for e in specs[k]['windows']:
                a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
                weight=np.maximum(weight,ease((fr-a+26)/26)*ease((b+23-fr)/24))
        if smax<.02 and geom['body'][s+'forearm']['min_mm']>-12 and not (natural and active):continue
        record[s]=project(x,g,z['world_transform'],s,natural,weight,polish)
    if not record:return
    y=folder/result_variant/k;y.mkdir(exist_ok=True,parents=True);np.savez_compressed(y/'worker.npz',**dict(z,local=x));root=int(np.flatnonzero(prior['parents']<0)[0]);base=np.load(specs[k]['input']['worker'])['local'];offset=(z['world_transform'][...,:3,:3]@(x[:,root,:3,3]-base[:,root,:3,3])[...,None])[0,:,0]
    (y/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(y/'worker.npz'),solver_sha256=sha(__file__),root_offset_m=offset.tolist(),arm=record,natural_elbow=natural)))
    evaluate(k,result_variant);assess((V,k));audit_part((k,result_variant));support((k,result_variant))
    if 'microwave' in k:
        import appliance,appliance_witness
        appliance.audit(k,result_variant);appliance_witness.check(k,result_variant)
    print(k,summarize(k,result_variant)['geometry_reasons'],[(s,x['minimum_forearm_clearance_mm'],x['max_wrist_error_mm']) for s,x in record.items()],flush=True)
if __name__=='__main__':
    for k in ['open_the_microwave_part2','store_the_toothbrushes_part1','store_the_toothbrushes_part2','organize_the_teaboxes_language','sort_the_rubbish_1l2r','organize_the_colorful_cups','open_the_microwave_from_scratch','flip_the_package_on_conveyor','open_the_microwave_part1','organize_the_glues_language']:
        try:fit(k,'overnight_skinned_elbow')
        except Exception:print(k,traceback.format_exc(),flush=True)
