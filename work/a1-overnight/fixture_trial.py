"""Test the object's authored mass and an independently estimated support plane separately."""
from sync import ART,HERE
import hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,str(HERE.parent/'a1-all-grasps'))
from passive_local import module
from airborne_speed import twist
def test(path):
    z=dict(np.load(path));meta=json.loads(path.with_name('meta.json').read_text());k=meta['key'];v=meta['variant'];witness=ART/'table_witness'/(k+'.json')
    if not witness.is_file():return
    out=ART/'fixture_trials'/v/(k+'.json');out.parent.mkdir(parents=True,exist_ok=True)
    if out.is_file() and json.loads(out.read_text())['worker']==meta['worker_sha256']:return
    w=json.loads(witness.read_text());asset=json.loads((ART/'authored_physics'/(k+'.json')).read_text())[0];body=next(row for row in asset['physics'] if row['root']=='/World/'+w['object'])
    mass=next(float(p['physics']['physics:mass']) for p in body['prims'] if 'physics:mass' in p['physics'])
    mu=next(float(p['physics']['physics:dynamicFriction']) for p in body['prims'] if 'physics:dynamicFriction' in p['physics'])
    corners=z['table_corners'].copy();corners[:,2]=w['witness_height'];trials={}
    # An authored material coefficient is not a measured pairwise skin friction coefficient.
    for label,delta in [('authored_mass',{}),('fixture_plane',{'table_corners':corners})]:
        for friction in (.65,mu):
            scene=dict(z,**delta);scene['mass']=np.array(mass)
            r=module.simulate(scene,mu=friction,stage='full');trials[label+'-'+str(friction)]=r
    scene=dict(z,mass=np.array(mass),initial_object_twist=twist(z['T'][int(z['b']):]))
    trials['conditional-0.65']=module.simulate(scene,stage='hold')
    out.write_text(json.dumps(dict(key=k,variant=v,worker=meta['worker_sha256'],authored_mass_kg=mass,authored_object_friction=mu,prior_mass_kg=float(z['mass']),witness=w,trials=trials)))
    print(k,v,trials['conditional-0.65']['passed'],[r['passed'] for r in trials.values()],flush=True)
if __name__=='__main__':
    paths=[p for p in ART.glob('passive/*/*/probe.npz') if p.parent.parent.name in ('overnight_material','overnight_finger_track','overnight_polish','overnight_exterior','overnight_rollout_fine','overnight_rollout','overnight_load','overnight_rollout_contact')]
    with ProcessPoolExecutor(3) as pool:list(pool.map(test,paths))
