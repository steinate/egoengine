"""Preserve the working hand while moving the anatomical elbow clear of the active finger-to-camera rays."""
from girdle_trajectory import *
from qualification import specs,worker_path,summarize,evaluate,assess,sha,folder,plan
import appliance,drawer_free
from render_queue import render
V='overnight_visible_elbow'

def setup(k,g,s):
    cam=np.load(run/'a1-camera-release/published'/k/specs[k]['view']/'extrinsics.npz')
    centres=np.broadcast_to(cam['T_world_from_camera_usd'],(len(g),4,4))[:,:3,3]
    sk=skins[s];tips=np.stack([np.stack([sk.points(M)[ii].mean(0) for ii in sk.tip]) for M in g])*.001
    phase=np.zeros(len(g))
    for e in specs[k]['windows']:
        if e['side'][0].upper()==s:
            a=e['start'];b=e['end_exclusive'];phase[a:b]=1.
    return centres,tips,phase

def rays(centres,tips,phase):
    def ten(a):return torch.as_tensor(np.array(a),dtype=torch.float32,device='cuda')
    cs,T,w=map(ten,(centres,tips,phase))
    ray=F.normalize(cs[:,None,:]-T,dim=-1);length=torch.linalg.norm(cs[:,None,:]-T,dim=-1)
    def loss(P):
        # For each digit, find the closest surface sample strictly between that digit and the lens.
        v=P[:,:,None,:]-T[:,None,:,:]
        along=(v*ray[:,None]).sum(-1)
        lateral=torch.linalg.norm(v-along[...,None]*ray[:,None],dim=-1)
        margin=torch.maximum(lateral,torch.maximum(.016-along,along-length[:,None]+.015)).amin(dim=1)
        cost=F.relu(.036-margin)*1000
        return ((cost.square()*w[:,None]).sum()/(5*w.sum()).clamp_min(1),margin.detach())
    return loss

def task(k,parent):
    src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();s=specs[k]['windows'][0]['side'][0].upper();G=fk(x,prior['parents'],z['world_transform']);params=setup(k,G,s);rec=project(x,G,z['world_transform'],s,natural=True,steps=290,sightline=rays(*params))
    dest=folder/V/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x));base=read(src.with_name('config.json'));cfg={m:base[m] for m in ('scene_override','root_offset_m') if m in base}
    (dest/'config.json').write_text(json.dumps(dict(**cfg,parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),trajectory_solver_sha256=sha(HERE/'girdle_trajectory.py'),worker_sha256=sha(dest/'worker.npz'),arm=rec)))
    evaluate(k,V);assess((V,k))
    if k.startswith('push_the_storagefurniture'):drawer_free.measure(k,V);appliance.audit(k,V)
    score=summarize(k,V);print(k,rec['min_ray_clearance_mm'],rec['max_wrist_error_mm'],score['geometry_reasons'],flush=True)
    if not score['geometry_reasons']:render(k,V)
if __name__=='__main__':
    for key,parent in [('push_the_storagefurniture_right_arm_top','overnight_beam_push'),('open_the_trashcan','overnight_bounded_body')]:
        try:task(key,parent)
        except Exception:print(key,traceback.format_exc(),flush=True)
