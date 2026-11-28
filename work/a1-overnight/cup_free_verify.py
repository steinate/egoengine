"""Free-cup simulation against geometry checked against every original triangle, with no-hand controls."""
from airborne_speed import *
from concurrent.futures import ThreadPoolExecutor
def trial(args):
    probe,mu,mass,control=args
    r=json.loads(probe.with_name('meta.json').read_text());k=r['key'];d=ART/'cup_collision'/k;src=d/'parts.npz';doc=json.loads((d/'geometry.json').read_text())
    assert doc['cad_sha']==r['cad_sha'] and doc['parts_sha']==hashlib.sha256(src.read_bytes()).hexdigest() and doc['bbox_error_mm']<.05 and max(t['max_outside_mm'] for t in doc['parts'])<1.2
    z={k:v for k,v in np.load(probe).items() if not k.startswith('obj_')};z.update(dict(np.load(src)));z.update(mass=np.array(mass),initial_object_twist=twist(z['T']))
    if control:
        for s in list(z):
            if s.startswith('after_pos_'):z[s]=z[s]+[3.,0.,0.]
    test=module.simulate(z,mu=mu,stage='hold')
    out=ART/'cup_free'/r['variant']/k/str(r['event']);out.mkdir(parents=True,exist_ok=True);rec=dict(trial=test,worker=r['worker'],cad=doc['cad_sha'],parts=doc['parts_sha'],hand_removed=control,mu=mu,assumed_mass_kg=mass,probe_sha=hashlib.sha256(probe.read_bytes()).hexdigest(),simulator=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())
    (out/(str(mass)+'-'+str(mu)+'-'+str(control)+'.json')).write_text(json.dumps(rec))
    print(r['event'],mu,mass,control,test,flush=True)
if __name__=='__main__':
    v=sys.argv[1] if len(sys.argv)>1 else 'overnight_cups_clearance_1';k='organize_the_colorful_cups'
    extract('tar cf - cup_collision/'+k);probes=sorted((ART/'airborne'/v/k).glob('*/probe.npz'))
    jobs=[(p,mu,mass,control) for p in probes for mass,mu,control in [(.05,.65,False),(.05,.45,False),(.15,.65,False),(.05,.65,True)]]
    with ProcessPoolExecutor(3) as pool:list(pool.map(trial,jobs))
