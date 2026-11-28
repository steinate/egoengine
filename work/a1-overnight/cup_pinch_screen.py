"""Screen native finger solutions from before first touch, with finite fingertip effort and a free cup."""
from cup_support_trial import *
from scipy.spatial import cKDTree
from functools import lru_cache
from itertools import product
from rollout_grip import names
K='organize_the_colorful_cups'
V='overnight_cups_handle_load_pinch1'
PARENT='overnight_cups_clearance_1'

@lru_cache(1)
def scene_inputs():
    path=ART/'cup_collision'/K
    cad=dict(np.load(path/'material.npz'));tri=cad.pop('tri')
    surface=tri.mean(1);normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    handle=(surface[:,0]>.037)&(surface[:,1]>.015)&(surface[:,1]<.05)
    return cad,surface[handle],normal[handle],cKDTree(surface[handle]),dict(np.load(path/'parts.npz'))

def simulate_seed(job):
    motion,j,mu,mass,gain,control,coverage=job
    cad,surf,nrm,tree,parts=scene_inputs();s='LR'[j]
    root=ART/'airborne'/PARENT/K/str(j);meta=json.loads((root/'meta.json').read_text())
    base=dict(np.load(ART/'media'/PARENT/K/'worker.npz')); x=np.load(motion)['local']
    a,b=((116,352),(607,862))[j];air,stop=meta['frames']
    start=a-35 if coverage=='acquire' else air;end=min(air+35,stop) if coverage=='short' else stop if coverage=='carry' else b+18
    T=cad['T'+str(j)][start:end];w=base['world_transform'];g=fk(x[start:end],prior['parents'],w if w.ndim==2 else w[start:end])
    sk=rig(s);scene=dict(parts,T=T,b=np.array(max(0,air-start)),e=np.array(min(stop,end)-start),mass=np.array(mass),table_corners=cad['corners'])
    if coverage=='acquire':
        plates=dict(np.load(ART/'cup_collision'/K/'saucers.npz'));center=np.array([-.14,-.025,1.0])
        scene['rack_T']=np.eye(4);scene['rack_T'][:3,3]=center
        for name,verts in plates.items():scene['rack_'+name]=verts-center
    else:
        scene['initial_object_twist']=twist(T)
    for key in np.load(root/'probe.npz').files:
        if key.startswith('after_g_'):scene[key]=None
    mid=np.clip((air+stop)//2-start,0,len(T)-1)
    scene=reskin(scene,g,sk,s,mid)
    # Identify the real contacting skin points before selecting a squeeze direction.
    P=(sk.points(g[mid])*.001-T[mid,:3,3])@T[mid,:3,:3]
    use={};pairs=[]
    for digit,ids in zip(('Thumb','Index','Mid'),sk.tip[:3]):
        dist,ind=tree.query(P[ids]);closest=np.argsort(dist)[:6]
        # Orient CAD normals towards the distal bone rather than relying on mesh winding.
        center=(scene['after_pos_'+s+'_'+digit+'3'][mid]-T[mid,:3,3])@T[mid,:3,:3]
        N=nrm[ind[closest]].copy();N*=np.where(((center-surf[ind[closest]])*N).sum(1)<0,-1.,1.)[:,None]
        direction=N.mean(0);direction/=max(np.linalg.norm(direction),1e-8)
        use[digit]=(direction,float(dist[closest].mean()))
    thumb,d0=use['Thumb']
    for digit in ('Index','Mid'):
        v,d=use[digit]
        if v@thumb<-.18 and max(d0,d)<.004:pairs.append(digit)
    if gain and pairs and not control:
        frames=np.arange(start,end)
        weight=np.clip((frames-a+4)/5,0,1)*np.clip((b+2-frames)/4,0,1)
        for digit,kappa in [('Thumb',1.)]+[(name,1/len(pairs)) for name in pairs]:
            nm=s+'_'+digit+'3';ori=scene['after_rot_'+nm]
            # A force attached to a finger, scheduled only during grip. No feedback from the prescribed object trajectory.
            direction=ori[mid].T@(T[mid,:3,:3]@use[digit][0])
            scene['preload_'+nm]=-gain*kappa*weight[:,None]*(ori@direction)
    if control:
        for key in scene:
            if key.startswith('after_pos_'):scene[key]=scene[key]+[3.,0.,0.]
    trial=module.simulate(scene,mu=mu,stage='full' if coverage=='acquire' else 'hold')
    out=ART/'cup_seed_screen'/motion.parent.name/motion.stem
    out.mkdir(exist_ok=True,parents=True)
    rec=dict(motion=sha_file(motion),source=str(motion),mass=mass,mu=mu,side=s,first=start,last=end-1,stage=coverage,hand_removed=control,pinch_newtons=gain,opposed_fingers=pairs,material_pad={k:[v.tolist(),d] for k,(v,d) in use.items()},trial=trial)
    (out/f'{s}-{coverage}-{mu}-{mass}-{gain}-{int(control)}.json').write_text(json.dumps(rec))
    return rec
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('side',choices=['L','R']);parser.add_argument('files',nargs='+',type=Path);parser.add_argument('--stage',default='short');args=parser.parse_args()
    jobs=[(f,'LR'.index(args.side),.65,.05,n,False,args.stage) for f,n in product(args.files,[0.,1.5,3.])]
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(simulate_seed,jobs):
            t=r['trial'];print(Path(r['source']).stem,r['pinch_newtons'],r['opposed_fingers'],t['passed'],t['max_carry_error_mm'],t['max_carry_rotation_deg'],t['peak_normal_per_contact_N'],flush=True)
