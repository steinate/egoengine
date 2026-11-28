"""Install verified cloth IK and camera inputs beside the existing stage archives, atomically."""
from cloth_render import *
import os
def archive():
    keys=('fold_short_shirts','fold_short_pants','fold_towels')
    series='cloth-pinch-release'
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as t:
        for k in keys:
            c=Fold(k)
            for n in ('analysis.json','native.json','view-audit.json','bilateral.json','cloth-pinch','worker.npz','outline-check.json'):t.add(c.o/n,k+'/'+n)
            for v in ('tasks','front'):
                for n in ('extrinsics.npz','source.json'):t.add(c.p/v/n,k+'/'+v+'/'+n)
                cfg=read(c.o/'rendered'/v/'input.json');cfg['worker']=remote+'/'+series+'/'+k+'/worker.npz'
                txt=json.dumps(cfg).encode();it=tarfile.TarInfo(k+'/'+v+'/input.json');it.size=len(txt);t.addfile(it,io.BytesIO(txt))
                for n in ('render.json','pair.mp4'):t.add(c.o/'rendered'/v/n,k+'/'+v+'/'+n)
        t.add(dest/'index.json','index.json');t.add(ROOT/'source-camera.json','source-camera.json')
        for n in sorted(here.glob('cloth_*.py')):t.add(n,'methods/'+n.name)
        for n in ('dispatch.py','render_batch.py','camera_source_check.py'):t.add(here/n,'methods/'+n)
    sig=hashlib.sha256(buf.getvalue()).hexdigest()[:12]
    staging=remote+'/.cloth-'+sig
    subprocess.run([*SSH,'mkdir -p '+staging+' && tar xf - -C '+staging],input=buf.getvalue(),check=True)
    verify="""import pathlib,sys,json,hashlib,os
src=pathlib.Path(sys.argv[1]);dst=src.parent/'cloth-pinch-release'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for d in src.glob('fold_*'):
 for view in ('tasks','front'):
  p=d/view;rec=json.loads((p/'render.json').read_bytes())
  assert rec['inputs'][0]==sha(d/'worker.npz') and rec['inputs'][1]==sha(p/'extrinsics.npz') and rec['output_sha256']==sha(p/'pair.mp4')
if dst.exists():raise FileExistsError(dst)
src.rename(dst)
for n,old in [('dispatch.py','170cf0795a7eb461fabcdf98fa7c6e53493fb41fdb1b9b6f83443a0bf9e77da7'),('render_batch.py','851bbc63426da41b9f8085cfb48f946ba5635297acb5168c660cd831efe05f4b')]:
 p=dst.parent/n
 if sha(p)!=old:raise ValueError('deployment changed: '+n)
 tmp=p.with_suffix('.cloth-update');tmp.write_bytes((dst/'methods'/n).read_bytes());os.replace(tmp,p)
print(dst)"""
    subprocess.run([*SSH,'python3 - '+staging],input=verify.encode(),check=True)
if __name__=='__main__':archive()
