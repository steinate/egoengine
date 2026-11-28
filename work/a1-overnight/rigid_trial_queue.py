"""Stage gravity probes by their exact registered Worker pose before testing them."""
from patch_rollouts import *

def collect():
    families=['overnight_collider_seating','overnight_thoracic_turn','overnight_compliant_rim','overnight_loaded_tray','overnight_unloaded_bounds','overnight_event_composite','overnight_secured_handle','overnight_planted_stance']
    listing="""import pathlib,json,sys
root=pathlib.Path('airborne');print(json.dumps([(str(f.parent),json.loads(f.read_text())['worker']) for v in sys.argv[1:] for f in (root/v).glob('*/*/meta.json')]))"""
    rows=json.loads(subprocess.run(SSH+['cd '+ROOT+' && python3 - '+' '.join(families)],input=listing,text=True,capture_output=True,check=True,timeout=30).stdout)
    jobs=[]
    for name,worker in rows:
        d=Path(name)
        if len(d.parts)!=4 or not all(s.replace('_','').isalnum() for s in d.parts):raise ValueError(name)
        p=ART/d/'probe.npz';meta=p.with_name('meta.json')
        if not p.exists() or not meta.exists() or json.loads(meta.read_text())['worker']!=worker:
            extract('tar cf - '+str(d/'probe.npz')+' '+str(d/'meta.json'))
        if json.loads(meta.read_text())['worker']!=worker:continue
        result=p.with_name('result.json');auth=p.with_name('authored_mass.json')
        if (not result.exists() or json.loads(result.read_text())['worker']!=worker
                or (ART/'asset_mass'/(d.parts[2]+'.json')).is_file() and (not auth.exists() or json.loads(auth.read_text())['worker']!=worker)):jobs.append(p)
    with ProcessPoolExecutor(3) as pool:list(pool.map(execute,jobs))
    print('sources',len(rows),'updated',len(jobs),flush=True)
if __name__=='__main__':collect()
