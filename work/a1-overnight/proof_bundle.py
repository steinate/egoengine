"""Include measured evidence in the matching IK archive without mixing candidates or touching frozen tasks."""
from publish import *
from collections import Counter
def pack():
    origin=load(B/'status/source-origin.json');timebase=load(B/'status/timebase.json');reviews={r['key']:r for r in load(B/'review.json')};count=0
    for k,p in plan.items():
        if p['freeze']:continue
        dst=D/'InternData-A1-逐任务IK'/(k+'.zip')
        if not dst.is_file():continue
        with zipfile.ZipFile(dst) as zp:
            cfg=json.loads(zp.read('config.json'));motion=cfg['worker_sha256'];r=reviews[k];proof=dict(task=k,worker_sha256=motion,source=origin.get(k),timebase=timebase.get(k),receipts={})
            if r['worker']==motion:proof['displayed_review']={key:r[key] for key in ['version','status','visual','reasons','physics']}
            receipts=proof['receipts']
            for source in ['camera_target','authored_physics','table_witness','rgb_motion','asset_mass']:
                base=B/source/(k+'.json')
                if base.is_file():proof[source]=load(base)
            for family in ['parts','wrench','scene','appliance','mechanics','knob_skin','cloth_relative','fixture_trials','drawer_free','appliance_witness','door_pressure','cloth_witness','lid_gravity','drawer_stop','leaf_diagnosis','surface_equivalence']:
                for f in (B/family).glob('*/'+k+'.json'):
                    data=load(f)
                    if data.get('worker',data.get('worker_sha256'))==motion:receipts[str(f.relative_to(B))]=data
            for fam in ['passive','airborne','hand_forces']:
                pattern='*/'+k+('/*/result.json' if fam=='airborne' else '/result.json')
                for f in (B/fam).glob(pattern):
                    data=load(f)
                    if data.get('worker',data.get('worker_sha256'))==motion:receipts[str(f.relative_to(B))]=data
            for f in (B/'airborne').glob('*/'+k+'/*/authored_mass.json'):
                data=load(f)
                if data['worker']==motion:receipts[str(f.relative_to(B))]=data
            for f in (B/'native_fixture_trials').glob('*/'+k+'.json'):
                data=load(f)
                if data['inputs']['worker']==motion:receipts[str(f.relative_to(B))]=data
            for f in (B/'airborne').glob('*/'+k+'/*/loaded-trial.json'):
                data=load(f)
                if data['worker']==motion:receipts[str(f.relative_to(B))]=data
            if (B/'rgb_refit'/k/'observed.json').is_file():proof['independent_source_test']=load(B/'rgb_refit'/k/'observed.json')
            for path in (B/'isaac_free').glob('*/'+k+'/result.json'):
                rec=load(path)
                if rec['worker']==motion:receipts[str(path.relative_to(B))]=rec
            blob=json.dumps(proof,ensure_ascii=False,sort_keys=True,indent=2).encode()
            helper=(HERE/'replay.py').read_bytes()
            if 'validation.json' in zp.namelist() and zp.read('validation.json')==blob and 'replay.py' in zp.namelist() and zp.read('replay.py')==helper:continue
            with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False,suffix='.zip') as fd:
                temp=Path(fd.name)
                with zipfile.ZipFile(fd,'w',compression=zipfile.ZIP_DEFLATED) as za:
                    for item in zp.infolist():
                        if item.filename not in ('validation.json','replay.py'):za.writestr(item,zp.read(item))
                    za.writestr('replay.py',helper)
                    za.writestr('validation.json',blob)
        with zipfile.ZipFile(temp) as zp:
            assert zp.testzip() is None
            assert hashlib.sha256(zp.read('worker.npz')).hexdigest()==motion
        os.replace(temp,dst);count+=1
    return count
if __name__=='__main__':
    with (B/'publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);print('updated archives',pack())
