from pathlib import Path
import hashlib,shutil,json,sys
r=Path(__file__).resolve().parent;k=sys.argv[1];v=r/(sys.argv[2] if len(sys.argv)>2 else 'planes_final');opt=r.parent/'a1-recorded-camera/tasks'/k;out=v/'review/tasks'/k;out.mkdir(exist_ok=True,parents=True);m=json.loads((opt/'input.json').read_text());w=v/'final'/k/'worker.npz';m.update(worker=str(w),worker_sha256=hashlib.sha256(w.read_bytes()).hexdigest());(out/'input.json').write_text(json.dumps(m));shutil.copy2(opt/'extrinsics.npz',out/'extrinsics.npz')
