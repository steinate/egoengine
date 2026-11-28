"""Render and fetch calibrated cube episodes with immutable scene and source-video signatures."""
from cube_motion import *
from collect import composer
import io,tarfile,subprocess,shutil
# Respect the host's configured ProxyJump when the temporary master has gone.
# ProxyCommand=none silently forced a direct connection after VPN interruptions.
SSH=['ssh','-S','none','-o','ControlMaster=no','-o','BatchMode=yes','-o','ConnectTimeout=10','aliyun']
BASE='/dev/shm/a1-stack-grip'
def stage(k):
 c=Stack(k,'L');buf=io.BytesIO();w=c.out/'worker.npz';sha=hashlib.sha256(w.read_bytes()).hexdigest()
 with tarfile.open(fileobj=buf,mode='w') as t:
    t.add(w,k+'/worker.npz')
    for v in (c.row['recorded_view'],'front'):
        cam=c.p/v/'extrinsics.npz';assert hashlib.sha256(cam.read_bytes()).hexdigest()==c.row['inputs'][v][1]
        t.add(cam,k+'/'+v+'/extrinsics.npz');cfg=read(c.p/v/'source.json');cfg.update(worker=BASE+'/'+k+'/worker.npz',worker_sha256=sha)
        for n in ('worker_guard','front_surface'):cfg.pop(n,None)
        data=json.dumps(cfg).encode();e=tarfile.TarInfo(k+'/'+v+'/input.json');e.size=len(data);t.addfile(e,io.BytesIO(data))
 subprocess.run([*SSH,'mkdir -p '+BASE+' && cd '+BASE+' && tar xf -'],input=buf.getvalue(),check=True)
def fetch(k):
 c=Stack(k,'L');dr=c.out/'rendered';dr.mkdir(exist_ok=True);(dr/'videos').mkdir(exist_ok=True);files={};views={}
 for v,suffix in [(c.row['recorded_view'],''),('front','-front')]:
    d=dr/v;d.mkdir(exist_ok=True)
    for n in ('render.json','pair.mp4','input.json'):(d/n).write_bytes(subprocess.check_output([*SSH,'cat '+BASE+'/'+k+'/'+v+'/'+n]))
    rec=read(d/'render.json');sha=hashlib.sha256((c.out/'worker.npz').read_bytes()).hexdigest();assert rec['inputs']==[sha,*c.row['inputs'][v][1:]] and rec['frames']==c.row['frames'] and rec['max_camera_matrix_error']<1e-7 and rec['max_pts_error_s']<.001 and rec['output_sha256']==hashlib.sha256((d/'pair.mp4').read_bytes()).hexdigest()
    views[v]=dict(frames=c.row['frames'],robot_sha256=rec['inputs'][3],video_sha256=rec['output_sha256']);files[k+suffix]=d/'pair.mp4'
 composer.CACHE=dr;composer.compose(dict(c.row,config=dict(views=views)),files)
if __name__=='__main__':
 for k in sys.argv[2:]:{'stage':stage,'fetch':fetch}[sys.argv[1]](k)
