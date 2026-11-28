"""Release each airborne object with its authored mass and recorded initial velocity, including a no-hand control."""
from airborne_speed import *
def test(p):
    receipt=p.with_name('authored_mass.json');meta=json.loads(p.with_name('meta.json').read_text());k=meta['key'];asset=ART/'asset_mass'/(k+'.json')
    if not asset.is_file():return
    data=json.loads(asset.read_text())['values'].get(meta['object'])
    if not data or len(data['bodies'])!=1:return
    mass=data['bodies'][0]['mass_kg'];hash0=hashlib.sha256(p.read_bytes()).hexdigest()
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous.get('probe_sha256')==hash0 and 'no_hand' in previous:return
    z=dict(np.load(p));z['initial_object_twist']=twist(z['T']);z['mass']=np.array(mass);cases={str(mu):module.simulate(z,mu=mu,stage='hold') for mu in (.45,.65)}
    control={key:(value+[3.,0,0] if key.startswith('after_pos_') else value) for key,value in z.items()}
    no_hand=module.simulate(control,mu=.65,stage='hold')
    result=dict(no_hand=no_hand,key=k,event=meta['event'],worker=meta['worker'],object=meta['object'],mass_kg=mass,source=data,probe_sha256=hash0,trials=cases)
    tmp=receipt.with_suffix('.write');tmp.write_text(json.dumps(result));tmp.replace(receipt)
    print(k,meta['variant'],meta['event'],mass,cases['0.65']['passed'],flush=True)
if __name__=='__main__':
    extract('tar cf - asset_mass')
    with ProcessPoolExecutor(3) as pool:list(pool.map(test,ART.glob('airborne/*/*/*/probe.npz')))
