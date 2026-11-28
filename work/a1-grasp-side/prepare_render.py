from pathlib import Path
import hashlib,json,shutil,sys
run=Path(sys.argv[1]);stage=run/'a1-grasp-side';camera=run/'a1-recorded-camera';version,key=sys.argv[2:4];views=json.loads((camera/'body-view.json').read_text())[key]
worker=stage/version/'final'/key/'worker.npz';digest=hashlib.sha256(worker.read_bytes()).hexdigest()
for v in (['aligned'] if views['full_body'] else ['tasks'])+(['eyes'] if views.get('eye_alternate') or views['full_body'] else [])+(['overview'] if views.get('eye_alternate') else []):
    source=camera/v/key;target=stage/version/'review'/v/key;target.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/'extrinsics.npz',target/'extrinsics.npz');m=json.loads((source/'input.json').read_text());m.update(worker=str(worker),worker_sha256=digest);(target/'input.json').write_text(json.dumps(m,ensure_ascii=False));print(target)
