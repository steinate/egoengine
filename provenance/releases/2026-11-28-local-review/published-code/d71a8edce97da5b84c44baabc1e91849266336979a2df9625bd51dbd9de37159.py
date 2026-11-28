"""Stage the re-solved cloth actions and invoke the frozen Isaac 4.1 renderer."""
from cloth_verify import *
from collect import composer
import tarfile,io,subprocess,shutil
SSH=['ssh','-S','/tmp/a1-fold-control','-o','ProxyCommand=none','-o','ConnectTimeout=12','aliyun']
BASE='/dev/shm/a1-cloth-review/series'
def stage(k):
 c=Fold(k);file=c.o/'final.npz';sha=hashlib.sha256(file.read_bytes()).hexdigest();buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode='w') as t:
    t.add(file,k+'/worker.npz')
    for v in (c.row['recorded_view'],'front'):
        cam=c.p/v/'extrinsics.npz';assert hashlib.sha256(cam.read_bytes()).hexdigest()==c.row['inputs'][v][1]
        t.add(cam,k+'/'+v+'/extrinsics.npz');cfg=read(c.p/v/'source.json');cfg.update(worker=BASE+'/'+k+'/worker.npz',worker_sha256=sha)
        for legacy in ('worker_guard','front_surface'):cfg.pop(legacy,None)
        b=json.dumps(cfg).encode();info=tarfile.TarInfo(k+'/'+v+'/input.json');info.size=len(b);t.addfile(info,io.BytesIO(b))
 subprocess.run([*SSH,'mkdir -p '+BASE+' && cd '+BASE+' && tar xf -'],input=buf.getvalue(),check=True)
def fetch(k):
 c=Fold(k);o=c.o/'rendered';o.mkdir(exist_ok=True);(o/'videos').mkdir(exist_ok=True);files={};views={}
 sha=hashlib.sha256((c.o/'final.npz').read_bytes()).hexdigest()
 for v,suf in [(c.row['recorded_view'],''),('front','-front')]:
    d=o/v;d.mkdir(exist_ok=True)
    for n in ('pair.mp4','render.json','input.json'):(d/n).write_bytes(subprocess.check_output([*SSH,'cat '+BASE+'/'+k+'/'+v+'/'+n]))
    r=read(d/'render.json');prev=read(dest/'review'/k/v/'render.json');assert r['inputs']==[sha,*c.row['inputs'][v][1:]] and r['cloth_points_sha256']==prev['cloth_points_sha256'] and r['frames']==c.n and r['max_camera_matrix_error']<1e-7 and r['max_pts_error_s']<.001 and hashlib.sha256((d/'pair.mp4').read_bytes()).hexdigest()==r['output_sha256']
    files[k+suf]=d/'pair.mp4';views[v]=dict(frames=c.n,robot_sha256=r['inputs'][3],video_sha256=r['output_sha256'])
 composer.CACHE=o;composer.compose(dict(c.row,config=dict(views=views)),files)
if __name__=='__main__':
 cmd=sys.argv[1]
 for k in sys.argv[2:]:{'stage':stage,'fetch':fetch}[cmd](k)
