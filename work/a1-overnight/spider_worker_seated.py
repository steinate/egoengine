"""Run the official SPIDER sampling update on native Worker controls and free-cup trials."""
from cup_table_fit import *
from cup_grasp_dynamics import closing_forces
from finger_coordination import audit
from scipy.spatial import ConvexHull
from pathlib import Path
import sys
UPSTREAM=HERE/'upstream/spider-1d607af'
sys.path[:0]=[str(UPSTREAM),str(HERE/'upstream/python'),str(HERE/'physics_py310')]
from handle_ik import torch
from spider.config import Config
from spider.optimizers import sampling
import dynamic_passive as physics
PIN='1d607af226dcb5aeb8c1013335732ab513fff125'
SOLVER_SHA='a6797377a4040ef61f16871331761241891f3009723cddbffbb03449c160ba34'
PARENT='overnight_cups_free_fingers'
HORIZON=24

def optimize(j,strict=False,full=False,seated=False):
    assert sha(Path(sampling.__file__))==SOLVER_SHA
    k=K;s='LR'[j]
    parent='overnight_cups_handle_load_pinch3' if full and s=='L' else PARENT
    if seated: parent='overnight_cups_supported_pair'
    src,z,_,eq,h=setup(v=parent)
    out=HERE/('spider_worker_seated' if seated else 'spider_worker_full' if full else 'spider_worker_strict' if strict else 'spider_worker')/k/s;out.mkdir(parents=True,exist_ok=True)
    raw=HERE/'airborne'/parent/k/str(j);meta=read(raw/'meta.json');first,stop=meta['frames']
    original=np.load(raw/'probe.npz');obj=dict(np.load(HERE/'cup_collision'/k/'parts.npz'))
    T=original['T'] if full else original['T'][:HORIZON]
    e=specs[k]['windows'][j]
    if seated:
        # Start with the original resting cup, before first contact; include tilting and first lift.
        _,timeline=extract(k,j);air=first;first=e['begin']-24;T=timeline[first:air+24]
    horizon=len(T);w=z['world_transform'];frames=np.arange(first,first+len(T));world=w if w.ndim==2 else w[frames]
    x0=z['local'][frames];G0=fk(x0,prior['parents'],world);wrist=names.index(s+'_Hand')
    sk=skins[s];dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
    joints=[s+'_Hand']+[s+'_'+d+str(b) for d in DIGITS for b in (1,2,3)]
    sign=1 if s=='R' else -1
    units=np.r_[np.deg2rad([9,6,9,4,4,4,4]),[.003,.003,.003],np.deg2rad([5,5,5])]
    def motion(control):
        par=np.clip(control,-2,2)*units
        # One shared long-finger flexion plus four small individual residuals.
        curl=par[:,2:3]+par[:,3:7];x=x0.copy()
        for i,digit in enumerate(DIGITS):
            bend=par[:,0] if i==0 else curl[:,i-1]
            for b,weight in enumerate((.45,1.,.70),1):
                J=names.index(s+'_'+digit+str(b));v=np.zeros((len(T),3));v[:,2]=bend*weight*sign
                if i==0 and b==1:v[:,0]=par[:,1]
                x[:,J,:3,:3]=x[:,J,:3,:3]@R.from_rotvec(v).as_matrix()
        wp=G0[:,wrist].copy();wp[:,:3,3]+=(T[:,:3,:3]@par[:,7:10,None])[...,0]
        wp[:,:3,:3]=T[:,:3,:3]@R.from_rotvec(par[:,10:13]).as_matrix()@T[:,:3,:3].transpose(0,2,1)@wp[:,:3,:3]
        realize(x,G0,s,wp);g=fk(x,prior['parents'],world)
        P=np.stack([sk.points(gg)*.001 for gg in g]);scene=dict(obj,T=T,b=np.array(0),e=np.array(len(T)),mass=np.array(.05))
        scene['initial_object_twist']=np.r_[30*(T[1,:3,3]-T[0,:3,3]),30*R.from_matrix(T[0,:3,:3].T@T[1,:3,:3]).as_rotvec()]
        for name in joints:
            cloud=P[:,dom==names.index(name)];pos=cloud.mean(1);dv=cloud-pos[:,None];rep=dv[len(T)//2];u,_,vh=np.linalg.svd(rep.T@dv);u[:,:,-1]*=np.linalg.det(u@vh)[:,None]
            scene['after_g_'+name]=rep[ConvexHull(rep).vertices];scene['after_rot_'+name]=(u@vh).transpose(0,2,1);scene['after_pos_'+name]=pos
        forces=closing_forces(scene,s)
        if seated:
            scene.pop('initial_object_twist');scene['b']=np.array(e['begin']-first);scene['table_corners']=np.array(tables[k]['corners'])
            envelope=ease((frames-e['begin']+7)/8)
            forces={key:value*envelope[:,None] for key,value in forces.items()}
        scene.update(forces);return x,g,P,scene
    cfg=Config();cfg.device='cpu';cfg.num_samples=12;cfg.num_trace_topk_samples=0;cfg.num_trace_uniform_samples=0;cfg.temperature=.3;cfg.use_torch_compile=False;cfg.knot_steps=(1 if seated else horizon) if full else 8
    seed=1228+j+(100 if strict else 0);torch.manual_seed(seed);cfg.noise_scale=torch.ones((cfg.num_samples,horizon//cfg.knot_steps,len(units)),dtype=torch.float32);cfg.noise_scale[0]=0
    if seated:
        # Smooth transit controls are expressed on three time knots, expanded onto the true episode time.
        # The official interpolator requires an integer knot stride: choose a divisor of the interval.
        cfg.knot_steps=max(i for i in range(1,horizon) if horizon%i==0 and i<=horizon/2)
        cfg.noise_scale=torch.ones((cfg.num_samples,horizon//cfg.knot_steps,len(units)),dtype=torch.float32)
        cfg.noise_scale[0]=0
    records=[];controls=torch.zeros((horizon,len(units)));best=None
    def trial(control,mu):
        nonlocal best
        x,g,P,scene=motion(control);r=physics.simulate(scene,mu=mu,stage='full' if seated else 'hold')
        four=audit(x,prior['rest'],names,s,0,len(x));floor=float(depth(P,eq,h).max()*1000)
        crossing=[int(i) for i,gg in enumerate(g) if crossings(P[i]*1000,sk,gg,s)]
        err=float(r['max_carry_error_mm']);ang=float(r['max_carry_rotation_deg']);smooth=np.abs(np.diff(control,2,axis=0)).mean()
        loss=26*np.log1p(err/10)+.55*ang+55*(1-r['contact_fraction'])+6*np.log1p(max(0,r['peak_normal_per_contact_N']-15)/5)+12*max(0,floor)+2*four['failed_frames']+7*len(crossing)+7*smooth
        rec=dict(loss=float(loss),physics=r,four_finger_failed=four['failed_frames'],self_crossing_frames=[first+i for i in crossing],max_table_penetration_mm=max(0.,floor),mu=mu)
        return rec,x
    def admissible(result):
        return not result['self_crossing_frames'] and not result['four_finger_failed'] and result['max_table_penetration_mm']<=1e-4
    def batch(config,env,candidates,reference,env_param):
        scores=[]
        for control in candidates.detach().cpu().numpy():
            rec,_=trial(control,env_param['mu'])
            # SPIDER's sampler must never trade a visibly knotted hand for lower tracking error.
            score=-rec['loss'] if not strict or admissible(rec) else -1e7
            scores.append(score);records.append(rec)
        return candidates,torch.tensor(scores,dtype=torch.float32),torch.zeros(len(scores),dtype=torch.bool),{}
    update=sampling.make_optimize_once_fn(batch)
    baseline,_=trial(controls.numpy(),.65);history=[]
    for iteration,scale in enumerate([.36,.24,.13] if strict else [.8,.45,.25]):
        previous=controls.clone()
        controls,_,info=update(cfg,None,controls,(),env_params=[{'mu':.65},{'mu':.45}],sample_params={'global_noise_scale':scale})
        nominal,x=trial(controls.numpy(),.65);dry,_=trial(controls.numpy(),.45)
        if strict and not admissible(nominal):
            controls=previous;nominal,x=trial(controls.numpy(),.65);dry,_=trial(controls.numpy(),.45)
        history.append(dict(iteration=iteration,nominal=nominal,low_friction=dry))
        output=dict(key=k,side=s,seed=seed,official_commit=PIN,official_module=str(Path(sampling.__file__).relative_to(HERE)),official_module_sha256=SOLVER_SHA,entrypoint='spider.optimizers.sampling.make_optimize_once_fn',adapter_sha256=sha(__file__),parent=parent,parent_sha256=sha(src),frame_range=[first,first+len(T)-1],assumed_mass_kg=.05,samples=cfg.num_samples,knot_steps=cfg.knot_steps,baseline=baseline,iterations=history,evaluations=records,complete_episode=False,whole_airborne=full and not seated,seated_acquisition=seated,strict_geometry=strict)
        (out/'result.json').write_text(json.dumps(output));np.savez_compressed(out/'controls.npz',controls=controls.numpy(),local=x,frames=frames,units=units)
        print('official SPIDER',s,iteration,nominal,dry,flush=True)
