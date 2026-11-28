"""Private calibrated two-view rendering; never updates the public review page."""
from precision_motion import *
from cube_render import SSH
import subprocess,tarfile,io,shutil

BASE='/dev/shm/a1-affordance-candidates'


def stage(key,candidate,label):
    row=read(dest/key/'task.json');root=dest/'affordance-review'
    assert key not in read(root/'human-approval.json'),'Protected human-approved task'
    source=root/key/candidate;output=root/key/label;output.mkdir(exist_ok=True)
    worker=dict(np.load(source));assert len(worker['local'])==row['frames']
    shutil.copyfile(source,output/'worker.npz');digest=hashlib.sha256(source.read_bytes()).hexdigest()
    remote_root=BASE+'/'+key+'/'+label;buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as archive:
        archive.add(source,'worker.npz')
        for view in [row['recorded_view'],'front']:
            folder=dest/key/view;camera=folder/'extrinsics.npz'
            assert hashlib.sha256(camera.read_bytes()).hexdigest()==row['inputs'][view][1]
            archive.add(camera,view+'/extrinsics.npz')
            cfg=read(folder/'source.json');cfg.update(worker=remote_root+'/worker.npz',worker_sha256=digest)
            for name in ('worker_guard','front_surface'):cfg.pop(name,None)
            data=json.dumps(cfg).encode();member=tarfile.TarInfo(view+'/input.json');member.size=len(data)
            archive.addfile(member,io.BytesIO(data))
    subprocess.run([*SSH,'mkdir -p '+remote_root+' && cd '+remote_root+' && tar xf -'],input=buf.getvalue(),check=True)
    (output/'staging.json').write_text(json.dumps(dict(candidate=str(source),candidate_sha256=digest,
        views=[row['recorded_view'],'front'],remote=remote_root,state='private_not_accepted'),indent=2))
    print(remote_root,flush=True)


def run(key,label):
    cfg=read(dest/'affordance-review'/key/label/'staging.json')
    dirs=' '.join(cfg['remote']+'/'+v for v in cfg['views'])
    subprocess.run([*SSH,'bash /mnt/data/pengjiaqi/egoengine-workspace/run/run_env41.sh /mnt/data/pengjiaqi/egoengine-workspace/run/a1-camera-release/render.py '+dirs],check=True)


def fetch(key,label):
    out=dest/'affordance-review'/key/label;cfg=read(out/'staging.json');row=read(dest/key/'task.json')
    for view in cfg['views']:
        local=out/view;local.mkdir(exist_ok=True)
        for name in ['render.json','input.json','extrinsics.npz','pair.mp4']:
            data=subprocess.check_output([*SSH,'cat '+cfg['remote']+'/'+view+'/'+name]);(local/name).write_bytes(data)
        rec=read(local/'render.json')
        assert rec['inputs']==[cfg['candidate_sha256'],*row['inputs'][view][1:]]
        assert rec['frames']==row['frames'] and rec['max_camera_matrix_error']<1e-7 and rec['max_pts_error_s']<.001
        assert rec['output_sha256']==hashlib.sha256((local/'pair.mp4').read_bytes()).hexdigest()
    print(out,flush=True)


if __name__=='__main__':{'stage':stage,'run':run,'fetch':fetch}[sys.argv[1]](*sys.argv[2:])
