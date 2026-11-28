"""Search the mobilized hand on exact Isaac convex parts with shape-preserving local digit motion."""
from rollout_grip import *
from native_fixture_trial import native_scene
from report import plan

def fit(k):
    examples=[]
    for p in (ART/'native_fixture_trials').glob('*/'+k+'.json'):
        spec=json.loads(p.read_text())
        r=spec['trials']['hold-0.65'];strength=grade(r)
        examples.append((strength,spec['variant']))
    if not examples:return
    best_parent=min(examples)[1];raw=ART/'passive'/best_parent/k/'probe.npz';z,_,doc,meta=native_scene(raw);mode=meta.get('active_side') or plan[k]['events'][0]['window']['side'][0].upper();cached=ART/'native_grip_search'/k/'recipe.json'
    if cached.is_file():
        old=json.loads(cached.read_text())
        if old['parent_sha256']==meta['worker_sha256'] and old['native_collision_sha256']==doc['native_sha256'] and old['sim_sha256']==sha(Path(module.__file__)):return
    p=source(k,best_parent,meta['worker_sha256'])
    record=dict(np.load(p));base=record['local'];world=record['world_transform'];a,b=map(int,(z['b'],z['e']));g=fk(base,prior['parents'],world)
    scene=clip_probe(z,a,b);n=b-a
    params=qmc.Sobol(11,scramble=True,seed=930).random_base2(7)*2-1
    scale=np.r_[np.deg2rad([8,8,6,8,8,5,4,4]),[.0027,.0027,.0027]]
    def test(par,duration,mu=.65):
        z1=calc(base[a:a+duration],world if world.ndim==2 else world[a:a+duration],g[a:a+duration],mode,par[:8],clip_probe(scene,0,duration))
        off=(z1['T'][:,:3,:3]@par[8:,None])[:,:,0]
        for key in list(z1):
            if key.startswith('after_pos_'): z1[key]=z1[key]+off
        z1['initial_object_twist']=twist(scene['T']);res=module.simulate(z1,mu=mu,stage='hold')
        return grade(res)+.005*np.linalg.norm(par/scale),res
    seeded=np.zeros(11);screen=[]
    for row in np.vstack([seeded,params*scale]):
        val,res=test(row,min(n,32));screen.append((val,row))
    mid=[]
    for _,row in sorted(screen,key=lambda t:t[0])[:16]:
        val,res=test(row,min(n,110));mid.append((val,row))
    out=[]
    for _,row in sorted(mid,key=lambda t:t[0])[:5]:
        val,res=test(row,n);_,weak=test(row,n,.45)
        out.append((int(not res['passed'])+int(not weak['passed']),val+.3*grade(weak),row,res,weak))
    _,_,row,nom,weak=min(out,key=lambda t:t[:2]);path=ART/'native_grip_search'/k;path.mkdir(exist_ok=True,parents=True);res=dict(task=k,parent=best_parent,parent_sha256=sha(p),native_collision_sha256=doc['native_sha256'],frames=[a,b],digit_rad=row[:8].tolist(),material_wrist_m=row[8:].tolist(),nominal=nom,weak=weak,solver_sha256=sha(Path(__file__)),sim_sha256=sha(Path(module.__file__)))
    (path/'recipe.json').write_text(json.dumps(res));print(k,best_parent,nom,weak,flush=True)
if __name__=='__main__':
    tasks=sorted(p.name for p in (ART/'native_hulls').iterdir() if p.is_dir());tasks.sort(key=lambda k:k!='insert_the_flower_in_vase_right_arm')
    with ProcessPoolExecutor(3) as pool:list(pool.map(fit,tasks))
