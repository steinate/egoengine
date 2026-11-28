from pathlib import Path
import hashlib,os,json,shutil
root=Path(__file__).resolve().parent
target=root/'final'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare():
    rows=json.loads((root/'index.json').read_bytes())
    shutil.copyfile(root/'index.json',target/'index.json')
    for row in rows:
        k=row['key'];base=target/k;sha=digest(base/'worker.npz')
        for v in (row['recorded_view'],'front'):
            old=root/k/v;d=base/v;d.mkdir(exist_ok=True)
            for nm in ('source.json','extrinsics.npz'):shutil.copyfile(old/nm,d/nm)
            if k.startswith(('pour_','watering_')):continue
            if not (old/'render.json').exists() or not (old/'pair.mp4').exists() or (d/'render.json').exists():continue
            r=json.loads((old/'render.json').read_bytes())
            if r['inputs']==[sha,*row['inputs'][v][1:]] and r['output_sha256']==digest(old/'pair.mp4'):
                for nm in ('pair.mp4','render.json','input.json'):
                    shutil.copyfile(old/nm,d/nm)
if __name__=='__main__':prepare()
