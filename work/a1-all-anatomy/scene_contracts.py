"""Fetch small layout receipts only, then audit candidate skin against props/table."""
from precision_motion import *
from cube_render import SSH
from torso_fit import cloud
from native_table import NativeTable
import subprocess, shlex


def fetch():
    root=dest/'affordance-review'; approved=read(root/'human-approval.json')
    tasks=[r['key'] for r in read(dest/'index.json') if r['key'] not in approved]
    script='''import sys,json,hashlib
from pathlib import Path
out={}
for k in json.load(sys.stdin):
 p=Path('/mnt/data/pengjiaqi/egoengine-workspace/run/a1-layout')/k/'fit.json'
 if p.exists():
  b=p.read_bytes();d=json.loads(b)
  out[k]={'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'table_corners':d.get('table_corners'),'kind':d.get('kind'),'frames':d.get('frames')}
 else:out[k]={'error':'missing layout receipt'}
print(json.dumps(out))
'''
    data=subprocess.check_output([*SSH,'python3 -c '+shlex.quote(script)],input=json.dumps(tasks).encode())
    records=json.loads(data);assert set(records)==set(tasks)
    (root/'scene-contracts.json').write_text(json.dumps(records,indent=2))
    print('Fetched',len(records),'small layout receipts; no scene assets downloaded')


def audit(key,candidate):
    root=dest/'affordance-review';assert key not in read(root/'human-approval.json')
    row=read(dest/key/'task.json');contract=read(root/'scene-contracts.json')[key]
    z=np.load(root/key/candidate);G=fk(z['local'],parents,z['world_transform'])
    table=NativeTable(key)
    fields={p.parent.name:Field(p) for p in (dest/'fields/a1-hoi-quality'/key/'objects').glob('*/field.npz')}
    report=dict(task=key,candidate=candidate,candidate_sha256=hashlib.sha256((root/key/candidate).read_bytes()).hexdigest(),table_receipt=table.receipt,layout_receipt=contract,scope='full native hand and forearm vertices against available prop SDFs and finite actual-table component boxes; not whole-scene triangles',sides={})
    for side in 'LR':
        values={name:[] for name in ['table',*fields]}
        for frames in np.array_split(np.arange(len(G)),max(1,len(G)//24)):
            points=cloud(G[frames],side,1)
            sd=table.query(points)
            values['table'].extend(sd.min(1))
            for name,field in fields.items():values[name].extend(field.query(points,frames).min(1))
        report['sides'][side]={name:dict(min_mm=float(np.min(v)*1000),worst_frame=int(np.argmin(v)),penetration_over_1mm_frames=np.flatnonzero(np.array(v)<-.001).tolist()) for name,v in values.items()}
    report['status']='screen_only_requires_visual_and_physical_validation'
    (root/key/(Path(candidate).stem+'-scene.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':{'fetch':fetch,'audit':audit}[sys.argv[1]](*sys.argv[2:])
