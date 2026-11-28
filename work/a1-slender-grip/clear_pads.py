"""Fit bounded Worker joints to the recorded target field and separate adjacent fingers."""
from pathlib import Path
import sys, json, hashlib, shutil
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent
sys.path.insert(0, str(RUN/'a1-hoi-quality'))
task_args=sys.argv[1:]
sys.argv=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=4']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True})
sys.path.extend(str(RUN/p) for p in ('a1-articulation','a1-layout','a1-worker-five'))
from quality import ArmSkin, Human, tensor, table_distance, read, ARM_LOW, ARM_HIGH, FINGER_LOW, FINGER_HIGH
from solve_hoi import sdf
sys.path.insert(0,str(ROOT))
from audit import Skin, fk, audit, field_data
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def paired_surfaces(field, old_xyz, side, wide):
    """Pick two opposed surface patches within a locally graspable cross-section."""
    tri=np.load(field.with_name('tri.npz'))['tri'].astype(float)*1000
    rng=np.random.default_rng(27)
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    t=tri[rng.choice(len(tri),18000,p=area/area.sum())]
    uv=rng.random((len(t),2))
    uv=np.where(uv.sum(1)[:,None]>1,1-uv,uv)
    point=t[:,0]+uv[:,:1]*(t[:,1]-t[:,0])+uv[:,1:]*(t[:,2]-t[:,0])
    _,field_fn=field_data(field)
    eps=np.eye(3)*.7
    n=np.stack([field_fn(point+v)-field_fn(point-v) for v in eps],1)
    n/=np.maximum(.0001,np.linalg.norm(n,axis=1)[:,None])
    # Sample the nearby surface evenly, before forming the candidate pairs.
    _,ii=np.unique(np.round(point/1.5),axis=0,return_index=True);point=point[ii];n=n[ii]
    tree=cKDTree(point);anchors=[]
    median=np.median(old_xyz,axis=0)
    for pts in gaussian_filter1d(old_xyz,3,axis=0):
        # A median preference keeps the hand on the same section during the carry.
        seed=.65*pts+.35*median
        if np.linalg.norm(seed[0]-seed[1])>30 and not wide:
            seed=seed.mean(0)+.28*(seed-seed.mean(0))
        left=tree.query(seed[0],min(190,len(point)))[1]
        right=tree.query(seed[1],min(290,len(point)))[1]
        direction=point[right][None]-point[left][:,None]
        width=np.linalg.norm(direction,axis=2)
        direction/=np.maximum(1e-5,width[:,:,None])
        dots=np.einsum('ik,jk->ij',n[left],n[right])
        da=(direction*n[left][:,None]).sum(2)
        db=(direction*n[right][None]).sum(2)
        err=(np.linalg.norm(point[left]-seed[0],axis=1)[:,None]+np.linalg.norm(point[right]-seed[1],axis=1)[None]+
             .22*width+150*np.maximum(0,dots+.65)**2+130*np.maximum(0,da+.68)**2+
             130*np.maximum(0,.68-db)**2+5*np.maximum(width-(72 if wide else 35),0)+5*np.maximum(2-width,0))
        a,b=np.unravel_index(err.argmin(),err.shape)
        anchors.append([point[left[a]],point[right[b]]])
    return np.asarray(anchors)/1000

def solve(h, prior, d, row, field, fit, steps=420):
    side=row['side']
    sk=Skin(ROOT/f'skin-{side}.npz',prior,side)
    b,e=row['start'],row['stop']
    frames=np.unique(np.r_[np.arange(b,e,1),e-1])
    f=torch.as_tensor(frames,device='cuda')
    local=d['local']
    a=ArmSkin(h,side,local,d['world_transform'],False)
    q0=a.params()
    geom_data=np.load(field)
    geom=tuple(tensor(geom_data[k]) for k in ('dist','lo','hi','T'))
    geom=(geom[0][None,None],geom[1],geom[2],geom[3][f])
    qbase=q0[f]
    lo=tensor(np.r_[ARM_LOW,FINGER_LOW]);hi=tensor(np.r_[ARM_HIGH,FINGER_HIGH])
    limits=tensor([.025,.04,.11,.11,.11,.14,.18,.16,.16]+[.65]*5+[.4,.85,.9]*4)
    limits=tensor([.08,.10,.48,.48,.48,.55,.85,.6,.6]+[1.4]*5+[.65,1.3,1.4]*4)
    limits=tensor([.035,.05,.07,.07,.07,.12,.0001,.0001,.0001]+[.32]*5+[.25,.48,.55]*4)
    lower=torch.maximum(-limits, torch.minimum(lo-qbase,torch.zeros_like(qbase)))
    upper=torch.minimum(limits, torch.maximum(hi-qbase,torch.zeros_like(qbase)))
    coeff=np.zeros((len(sk.coef),len(a.order),4),np.float32)
    for k,j in enumerate(sk.bones): coeff[:,a.ids[j]]=sk.coeff[:,k]
    coef=tensor(coeff.reshape(len(coeff),-1).T.copy())
    baseR=a.rotations(qbase).detach()
    initial=a.basemat[f][:,a.changed,:3,:3]
    def points(delta):
        m=a.basemat[f].clone()
        m[:,a.changed,:3,:3]=initial@baseR.transpose(-1,-2)@a.rotations(qbase+delta)
        levels=[]
        for li,pi in zip(a.levelidx,a.pidx):
            levels.append((levels[-1][:,pi] if pi else a.world)@m[:,li])
        g=torch.cat(levels,1)
        return (g[:,:,:3,:].transpose(1,2).reshape(len(m),3,-1)@coef).transpose(1,2),g
    t=lambda v:torch.as_tensor(v,device='cuda',dtype=torch.long)
    tip=[t(v) for v in sk.tip]
    digit=[t(np.unique(sk.faces[i])) for i in range(5)]
    initial_motion=np.load(ROOT/'final'/row['task']/'worker.npz')['local']
    ref=ArmSkin(h,side,initial_motion,d['world_transform'],False)
    init_delta=ref.params()[f]-qbase
    delta=torch.maximum(lower,torch.minimum(upper,init_delta)).detach().requires_grad_(True)
    # The plane is expressed in the wrist frame so it follows rotation during insertion.
    plane=torch.zeros(len(f),3,3,device='cuda',requires_grad=True)
    opt=torch.optim.Adam([delta,plane],lr=.003)
    with torch.no_grad():
        orig,g=points(torch.zeros_like(delta))
        wrist=g[:,a.ids[h.idx(side+'_Hand')]]
        surface=sdf(orig,geom)*1000
        anchor=[surf.abs().argmin(1) for surf in [surface[:,i] for i in tip]]
        original_local=(orig-geom[3][:,None,:3,3])@geom[3][:,:3,:3]
        initial_table=table_distance(orig,fit).amin(1)*1000
    oldpads=torch.stack([original_local[torch.arange(len(f),device='cuda'),tip[j][anchor[j]]] for j in range(2)],1)
    carry_global=fk(initial_motion,prior['parents'],d['world_transform'])
    anchor_seed=[]
    from paired_pads import correspondences
    rawT=geom_data['T']
    field_data_cached=field_data(field)
    for ii in frames:
        x=(sk.points(carry_global[ii])-rawT[ii,:3,3]*1000)@rawT[ii,:3,:3]
        _,sdf_local=field_data_cached
        anchor_seed.append(x)
    ii, targets=correspondences(field,anchor_seed,sk,'glues' in row['task'])
    fixed=torch.as_tensor(ii,device='cuda'); targets=tensor(targets)
    ix=torch.arange(len(f),device='cuda')
    with torch.no_grad():
        base_depth=(-(sdf(orig,geom)*1000).amin(1)).cpu().numpy()
        from scipy.ndimage import maximum_filter1d,gaussian_filter1d
        mask=(base_depth>1.05).astype(float)
        local_weight=gaussian_filter1d(maximum_filter1d(mask,11),1.4).clip(0,1)
    hold_digits=4 if 'glues' in row['task'] else 3
    corners=tensor(read(RUN/'a1-camera-release/tables.json')[row['task']]['corners'])
    center=corners.mean(0); edge=F.normalize(corners[1:3]-corners[:2],dim=1)
    extent=((corners-center)@edge.T).abs().amax(0)
    for it in range(steps):
        opt.zero_grad()
        v,g=points(delta)
        ds=sdf(v,geom)*1000
        dist=(-ds+.1).relu()
        loss=120*dist.amax(1).square().mean()+28*(dist.amax()-.7).relu().square()+dist.square().mean()
        pts=(v-geom[3][:,None,:3,3])@geom[3][:,:3,:3]
        anchor_err=((pts[torch.arange(len(f),device='cuda')[:,None],fixed]-targets)*1000).norm(dim=-1)
        loss=loss+2*anchor_err.square().mean()+.02*anchor_err.max().square()
        # Choose a pair of opposing finger-pad surface vertices on each frame.
        # Evaluate SDF normals in world coordinates, using the very same field as validation.
        groups=[ids[(ds[:,ids]-.25).abs().topk(14,largest=False).indices] for ids in tip[:3]]
        allids=torch.cat(groups,1)
        vv=v[ix[:,None],allids]
        vv_sd=ds[ix[:,None],allids]
        eps=torch.eye(3,device='cuda')*.0007
        grad=F.normalize(torch.stack([sdf(vv+v0,geom)-sdf(vv-v0,geom) for v0 in eps],-1),dim=-1)
        x,y=vv[:,:14],vv[:,14:];xx,yy=grad[:,:14],grad[:,14:]
        u=(y[:,None]-x[:,:,None])*1000
        width=u.norm(dim=-1);u=u/(width[...,None]+.00001)
        normals=(xx[:,:,None]*yy[:,None]).sum(-1)
        force_a=(u*xx[:,:,None]).sum(-1);force_b=(u*yy[:,None]).sum(-1)
        max_width=min(75,max(42,1.25*row['pca_extent_mm'][1]))
        pair=(vv_sd[:,:14,None]-.25).square()+(vv_sd[:,None,14:]-.25).square()
        pair=pair+100*(normals+.58).relu().square()+75*((force_a+.42).relu().square()+(.42-force_b).relu().square())
        pair=pair+.7*((width-(max_width-3)).relu().square()+(3-width).relu().square())
        best=pair.flatten(1).amin(1)
        loss=loss+10*best.mean()+.30*best.max()
        pads=[]
        for j in range(hold_digits):
            sd=ds[:,tip[j]]
            which=(sd-.3).abs().argmin(1)
            pads.append(v[ix,tip[j][which]])
            loss=loss+(1.8 if j<2 else .65)*((sd[ix,which]-.3).square().mean())
            # Keep the grip at the previously used axial station on the asset.
            move=(pts[ix,tip[j][which]]-original_local[ix,tip[j][anchor[j]]]).norm(dim=1)*1000
            loss=loss+.009*(move-8).relu().square().mean()
        for j in range(1,4):
            ja,jb=[a.ids[h.idx(side+'_'+h.fingers[k]+'1')] for k in (j,j+1)]
            n=F.normalize(g[:,ja,:3,3]-g[:,jb,:3,3],dim=1)
            n=F.normalize(n+(wrist[:,:3,:3]@plane[:,j-1,:,None]).squeeze(-1),dim=1)
            # Project around the wrist to retain precision in metric world space.
            def project(ids):
                return ((v[:,ids]-wrist[:,None,:3,3])*n[:,None]).sum(-1)*1000
            overlap=(project(digit[j+1]).amax(1)-project(digit[j]).amin(1)+1.2).relu()
            loss=loss+(17 if j==1 else 1)*overlap.square().mean()
        loss=loss+(torch.minimum(initial_table,torch.zeros_like(initial_table))-table_distance(v,fit).amin(1)*1000).relu().square().mean()*4
        loss=loss+((delta[:,:9]/limits[:9]).square().mean()*.8+delta[:,9:].square().mean()*2)
        loss=loss+12000*delta[:,:9].diff(dim=0).square().mean()+1200*delta[:,9:].diff(dim=0).square().mean()+4500*delta.diff(n=2,dim=0).square().mean()+3*(delta-init_delta.clamp(-.5,.5)).square().mean()+.1*plane.square().mean()
        # Joint angular increments in radians, with an explicit per-frame penalty.
        q=qbase+delta
        speed=q[:,6:9].diff(dim=0).norm(dim=1)
        loss=loss+20000*(speed-.07).relu().square().mean()+250*(speed-.075).relu().max().square()
        outside=((v-center)@edge.T).abs()-extent
        desk=torch.maximum(outside.amax(-1),v[...,2]-center[2])*1000
        dep=(.4-desk.amin(1)).relu()
        loss=loss+22*dep.square().mean()+3*dep.amax().square()
        loss.backward(); opt.step()
        with torch.no_grad(): delta.copy_(torch.maximum(lower,torch.minimum(upper,delta)))
        if it in (int(steps*.70),int(steps*.90)):
            for group in opt.param_groups:group['lr']*=.4
    full=np.arange(max(0,b-18),min(len(local),e+18))
    gain=np.minimum(np.clip((full-b+18)/18,0,1),np.clip((e-1+18-full)/18,0,1))
    gain=gain*gain*(3-2*gain)
    gain*=np.interp(full,frames,local_weight,left=local_weight[0],right=local_weight[-1])
    dd=PchipInterpolator(frames,delta.detach().cpu().numpy(),axis=0)(full.clip(b,e-1))*gain[:,None]
    with torch.no_grad():
        base=q0[full]
        corrected=local[full[:,None],a.js,:3,:3]@(a.rotations(base).transpose(-1,-2)@a.rotations(base+tensor(dd))).cpu().numpy()
        local[full[:,None],a.js,:3,:3]=corrected
    g=fk(local,prior['parents'],d['world_transform'])
    return audit(g,sk,field,b,e,1)

def run(key):
    h=Human();prior=np.load(RUN/'human41/output/worker-mocap-prior.npz')
    pub=RUN/'a1-camera-release/published'/key
    view_name=read(pub/'config.json')['default_view']
    m=read(pub/view_name/'input.json')
    assert sha(m['worker'])==m['worker_sha256']
    d=dict(np.load(ROOT/'final'/key/'worker.npz'))
    output=ROOT/'correction'/key;output.mkdir(exist_ok=True,parents=True)
    fit=read(Path(m['layout'])/'fit.json')
    report=[]
    for row in read(ROOT/'baseline.json'):
        if row['task']!=key:continue
        field=RUN/'a1-hoi-quality'/key/'objects'/row['object']/'field.npz'
        after=solve(h,prior,d,row,field,fit)
        report.append(dict(source=row,after=after,object_field_sha256=sha(field)))
        print(key,row['side'],row['object'],after,flush=True)
    np.savez_compressed(output/'worker.npz',**d)
    for view in (view_name,'front'):
        source=pub/view
        if not (source/'input.json').exists():continue
        dest=output/view;dest.mkdir(exist_ok=True)
        setting=read(source/'input.json')
        assert setting['worker_sha256']==m['worker_sha256']
        setting['worker']=str(output/'worker.npz');setting['worker_sha256']=sha(setting['worker'])
        shutil.copyfile(source/'extrinsics.npz',dest/'extrinsics.npz')
        (dest/'input.json').write_text(json.dumps(setting))
    (output/'config.json').write_text(json.dumps(dict(stance_delta_world_m=read(ROOT/'spine'/key/'config.json')['stance_delta_world_m'],task=key,original_worker=m['worker_sha256'],worker=sha(output/'worker.npz'),solver=sha(__file__),events=report),indent=2))
if __name__=='__main__':
    for key in task_args:run(key)
    app.close()
