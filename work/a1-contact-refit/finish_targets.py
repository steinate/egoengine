"""Repair residual localized cases while leaving unrelated parts of the interaction unchanged."""
from pathlib import Path
import sys,shutil,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from polish import read,sha,dynamics,sets
from parcel import package_fit
root=Path(__file__).resolve().parent;run=root.parent;first=run/'a1-contact-refit';base=run/'a1-grasp-audit-1126'
sys.path.insert(0,str(run/'a1-slender-grip'));from audit import fk
prior=np.load(run/'human41/output/worker-mocap-prior.npz')
def fit(row):
 k=row['key'];v=row['recorded_view'];cfg=read(first/'smooth'/k/'config.json');src=np.load(cfg['refit']['baseline_worker']);data=dict(src);x=src['local'].copy();g=fk(x,prior['parents'],data['world_transform'])
 if k.startswith('pick_the_package'):
    cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz')['T_world_from_camera_cv'][:,:3,3];shape=np.load(run/'a1-body-contact/shape.npz')
    sampled=np.arange(0,len(x),4);candidates=[np.array([a,b,c]) for a,b,c in [[.095,-.13,.035],[.06,-.075,.01],[.14,-.16,.035],[.105,-.085,.01],[.16,-.095,.05]]]
    opts=[package_fit(x[sampled],g[sampled],prior,data['world_transform'],cam[sampled],shape,d,sampled)[1] for d in candidates]
    sh=candidates[np.argmin(opts)];x,_=package_fit(x,g,prior,data['world_transform'],cam,shape,sh,np.arange(len(x)));pars={'stance_m':sh.tolist(),'sample_costs':opts}
 elif k.startswith('heat_'):
    # Fit the early-contact phase independently, then restore the registered source approach inside the appliance.
    # The source arm was already in contact before reaching the enclosure.
    staged=np.load(run/'a1-contact-refit-v2/smooth'/k/'worker.npz')['local'];names=[n.split('/')[-1] for n in prior['names']]
    weights={}
    for side in 'LR':
        joints=[j for j in sets['arm']+sets['digits'] if names[j].startswith(side+'_')]
        t=np.arange(len(x));w=np.ones(len(x)) if side=='L' else np.clip((196-t)/24,0,1);w=w*w*(3-2*w);weights[side]=w
        a=x[:,joints,:3,:3];b=staged[:,joints,:3,:3]
        dq=Rotation.from_matrix((a.swapaxes(-1,-2)@b).reshape(-1,3,3)).as_rotvec().reshape(len(x),len(joints),3)
        x[:,joints,:3,:3]=a@Rotation.from_rotvec((w[:,None,None]*dq).reshape(-1,3)).as_matrix().reshape(a.shape)
    pars={'right_hand_transition_frames':[172,196],'parent':str(run/'a1-contact-refit-v2/smooth'/k/'worker.npz')}
 else:
    # Use the successful timing and both-hand trajectories. Slightly retract the first
    # right grasp along its observed approach direction just at the remaining intersecting frames.
    names=[n.split('/')[-1] for n in prior['names']];p=first/'smooth'/k/'worker.npz';x=np.load(p)['local'].copy();g=fk(x,prior['parents'],data['world_transform'])
    from arms import apply_ik,unit
    wr=names.index('R_Hand');wrist=g[:,wr,:3,3].copy();direction=unit(wrist[134]-wrist[162]);weight=np.exp(-.5*((np.arange(len(x))-163.5)/5)**2)
    target=wrist+direction*.0055*weight[:,None];xt=x.copy();apply_ik(xt,g,'R',names,prior['parents'],target,g[:,wr,:3,:3],np.zeros(len(x)))
    # Retain the refit's swivel outside the small patch.
    for j in [names.index('R_'+n) for n in ('Upperarm','Forearm','Hand')]:
        a=x[:,j,:3,:3].copy();dq=Rotation.from_matrix(a.swapaxes(-1,-2)@xt[:,j,:3,:3]).as_rotvec()
        x[:,j,:3,:3]=a@Rotation.from_rotvec(weight[:,None]*dq).as_matrix()
    pars={'right_grasp_patch':{'center':163.5,'sigma_frames':5,'offset_m':.0055,'direction':direction.tolist()},'parent':str(p)}
 dest=root/'smooth'/k;dest.mkdir(exist_ok=True,parents=True);data['local']=x;np.savez_compressed(dest/'worker.npz',**data)
 cfg['motion']['sha256']=sha(dest/'worker.npz');cfg['refit']={'baseline_sha256':sha(row['config']['views'][v]['input']['worker']),'baseline_worker':row['config']['views'][v]['input']['worker'],'pass4':pars,'solver_sha256':{a:sha(root/a) for a in ('finish_targets.py','parcel.py','swivel.py','arms.py')},'polish':{'before':dynamics(src['local']),'after':dynamics(x)}}
 for view in (v,'front'):
    d=dest/view;d.mkdir(exist_ok=True);info=cfg['views'][view];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=cfg['motion']['sha256']);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(first/'smooth'/k/view/'extrinsics.npz',d/'extrinsics.npz')
 (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print(k,flush=True)
for r in read(base/'batch.json'):
 if r['key'] in ['pick_the_package_on_conveyor','heat_the_food_in_the_microwave','sort_the_rubbish_1l2r']:fit(r)
