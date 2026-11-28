"""Test a bounded grasp preload at the actual phalanges for airborne segments, separating it from the object's source track."""
from airborne_inertia import *
from free_hand_load import preload
def solve(p):
    meta=json.loads(p.with_name('meta.json').read_text());k=meta['key'];scene=dict(np.load(p));src=ART/'asset_mass'/(k+'.json');body=json.loads(src.read_text())['values'].get(meta['object']) if src.is_file() else None
    authored=body['bodies'][0]['mass_kg'] if body and len(body['bodies'])==1 else None;mass=authored if authored else .05
    scene['mass']=np.array(mass);scene['initial_object_twist']=twist(scene['T']);d=ART/'carry_squeeze'/meta['variant']/k/str(meta['event']);d.mkdir(parents=True,exist_ok=True);dest=d/'result.json'
    if dest.exists() and json.loads(dest.read_text())['worker']==meta['worker']:return
    fields,feasible=preload(scene);np.savez_compressed(d/'forces.npz',**fields);trials={}
    for gain in [0.,.6,1.,1.7]:
        trials[str(gain)]=module.simulate(dict(scene,**{key:force*gain for key,force in fields.items()}),stage='hold')
    rec=dict(key=k,worker=meta['worker'],event=meta['event'],object=meta['object'],bounds=meta['frames'],mass_kg=mass,mass_from_asset=authored is not None,probe_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),forces_sha256=hashlib.sha256((d/'forces.npz').read_bytes()).hexdigest(),native_finger_forces=True,feasible_frames=feasible,trials=trials);dest.write_text(json.dumps(rec))
    print(k,meta['event'],len(feasible),[t['passed'] for t in trials.values()],flush=True)
if __name__=='__main__':
    files=[];solved=set()
    for f in sorted(ART.glob('airborne/*/*/*/probe.npz'),key=lambda p:p.stat().st_mtime,reverse=True):
        r=json.loads(f.with_name('meta.json').read_text());sig=(r['worker'],r['event'],r['key'])
        if sig not in solved:files.append(f);solved.add(sig)
    with ProcessPoolExecutor(3) as pool:list(pool.map(solve,files))
