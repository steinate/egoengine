"""Compare passive grasp and release with the original Isaac convex decomposition in material coordinates."""
from fixture_trial import *
from pathlib import Path
from scipy.spatial.transform import Rotation
def sha_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def native_scene(path):
    z=dict(np.load(path));info=json.loads(path.with_name('meta.json').read_text());k=info['key'];v=info['variant'];base=ART/'native_hulls'/k
    doc=json.loads((base/'receipt.json').read_text());npz=base/'world.npz';assert sha_file(npz)==doc['native_sha256']
    witness=json.loads((ART/'table_witness'/(k+'.json')).read_text());item=witness['object']
    fixture=next(j for j in doc['objects'] if j!=item);asset=json.loads((ART/'authored_physics'/(k+'.json')).read_text())[0];assert doc['source']==asset['path']
    body=next(p for p in asset['physics'] if p['root']=='/World/'+item)
    mass=next(float(p['physics']['physics:mass']) for p in body['prims'] if 'physics:mass' in p['physics'])
    native=dict(np.load(npz));replay=z['T'];z0={j:v for j,v in z.items() if not j.startswith(('obj_','rack_'))};z0['rack_T']=z['rack_T'];delta={}
    for name,tf,tag in ((item,replay[0],'obj'),(fixture,z['rack_T'],'rack')):
        hulls=[h for key,h in native.items() if key.startswith(name+'_')]
        previous=np.concatenate([x for key,x in z.items() if key.startswith(tag+'_') and key!=tag+'_T'])
        oldbounds=np.stack([previous.min(0),previous.max(0)])
        for i,h in enumerate(hulls):z0[f'{tag}_{i}']=(h-tf[:3,3])@tf[:3,:3]
        pts=np.concatenate([z0[f'{tag}_{i}'] for i in range(len(hulls))]);bounds=np.stack([pts.min(0),pts.max(0)])
        # Prior proxies may miss thin limbs, but mismatched placement or swapping parts would invalidate this test.
        delta[tag]=dict(proxy=oldbounds.tolist(),cooked=bounds.tolist(),center_offset_m=float(np.linalg.norm(bounds.mean(0)-oldbounds.mean(0))))
        if delta[tag]['center_offset_m']>.045:raise ValueError((k,tag,delta[tag]))
    z0['mass']=np.array(mass)
    return z0,delta,doc,info
def run(path):
    z0,delta,doc,info=native_scene(path);k=info['key'];v=info['variant'];mass=float(z0['mass']);replay=z0['T']
    rec=ART/'native_fixture_trials'/v/(k+'.json');rec.parent.mkdir(exist_ok=True,parents=True)
    sig=dict(worker=info['worker_sha256'],probe_sha256=sha_file(path),native_sha256=doc['native_sha256'],solver_sha256=sha_file(Path(__file__)),sim_sha256=sha_file(Path(module.__file__)))
    if rec.exists() and json.loads(rec.read_text())['inputs']==sig:return
    trials={}
    for mode in ('full','hold'):
        scene=dict(z0)
        if mode=='hold':scene['initial_object_twist']=twist(replay[int(z0['b']):])
        for mu in (.45,.65):
            trials[f'{mode}-{mu}']=module.simulate(scene,mu=mu,stage=mode)
        blank={name:(value+np.array([3.,0.,0.]) if name.startswith('after_pos_') else value) for name,value in scene.items()}
        trials[mode+'-no-hand']=module.simulate(blank,mu=.65,stage=mode)
    rec.write_text(json.dumps(dict(key=k,variant=v,inputs=sig,authored_mass_kg=mass,bounds=delta,trials=trials,contact_model='Isaac Sim 4.1 native convex parts in MuJoCo; force-limited native hand segment proxies, actual replay table, no object tracking force.')))
    print(k,v,[(k,v['passed']) for k,v in trials.items()],flush=True)
def safe(p):
    try:run(p)
    except Exception:
        import traceback
        print(str(p),traceback.format_exc(),flush=True)
if __name__=='__main__':
    paths=[p for p in ART.glob('passive/*/*/probe.npz') if (ART/'native_hulls'/p.parent.name/'receipt.json').is_file()]
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,paths))
