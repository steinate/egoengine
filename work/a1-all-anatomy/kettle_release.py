"""Validate and stage just the two updated kettle actions in the original scene with the original liquids."""
from kettle_motion import *
from kettle_clearance import clearance
from kettle_stance import solve as settle_stance
import view_audit,shutil,subprocess,tarfile,io
from collect import SSH,composer

def validate(c,idx,sigma,weight):
    os.environ['KETTLE_SIGMA']=str(sigma);os.environ['KETTLE_ELBOW_WEIGHT']=str(weight)
    d=dict(np.load(c.out/'polished.npz'));grip={n:v[idx] for n,v in d.items()}
    x=clearance(c,bake(c,grip)).astype(c.z['local'].dtype);W=c.z['world_transform'];ref=np.load(c.p/'source.npz')
    if os.environ.get('KETTLE_STANCE'):x=settle_stance(c,x).astype(c.z['local'].dtype)
    np.savez_compressed(c.out/'worker.npz',**dict(c.z,local=x))
    after,stats=metrics(c,x,True);_,before=metrics(c,c.z['local'],True)
    g=fk(x,parents,W);srcg=fk(ref['local'],parents,ref['world_transform'])
    contacts0=contacts(c.row,g,srcg,c.fs);sha=hashlib.sha256((c.out/'worker.npz').read_bytes()).hexdigest();paired_frames=np.flatnonzero(paired(g)).tolist()
    print(c.s,'baseline',before,'new',stats,'generic',contacts0,'bimanual',len(paired_frames),flush=True)
    for s,h in after.items():
        assert h['bad']==h['cross']==0 and h['joints']['肘横移']['max']<=8 and max(h['peak_steps'].values())<=6 and h['peak_steps'][s+'_Hand']<=4 and h['wrist_speed_peak_mm_frame']<=42 and h['wrist_accel_peak_mm_frame2']<=14
    assert not paired_frames and stats['palm_inner_frames']>=stats['frames']*.98 and stats['outer_palm_p05_mm2']>=75 and stats['max_depth_mm']<=4.05 and stats['slip_p95_mm']<2.
    pkg=c.out/'handle-grip';pkg.mkdir(exist_ok=True)
    np.savez_compressed(pkg/'grip.npz',**grip);shutil.copy2(c.out/'solver-input.npz',pkg/'solver-input.npz')
    cfg=read(c.p/'analysis.json');hw=dict(start=c.a,stop=c.b,tilt_frame=int(c.a+np.argmax(deg(np.linalg.norm(matrot(c.O[c.a:c.b,:3,:3]),axis=1)))),before=before,after=stats,fit_index=idx,rotation_sigma=sigma,elbow_weight=weight,source_sha256=cfg['worker_sha256'],contact_tolerance_mm=2.5)
    (pkg/'measurements.json').write_text(json.dumps(hw));cfg.update(worker_sha256=sha,after=after,contacts=contacts0,kettle_wrap=hw)
    (c.out/'analysis.json').write_text(json.dumps(cfg,ensure_ascii=False));(c.out/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=paired_frames)))
    for v in ('tasks','front','task.json'):
        if not (c.out/v).exists():(c.out/v).symlink_to(c.p/v)
    shutil.copy2(c.p/'worker.npz',pkg/'parent-worker.npz')
    native_audit.dest=view_audit.dest=c.out.parent
    assert not native_audit.run(c.row)[1];view_audit.inspect(c.key)
def render(c):
    base=os.environ.get('KETTLE_RENDER_ROOT',remote+'/kettle-wrap')
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as t:
        t.add(dest/'index.json','index.json')
        for n in ('worker.npz','analysis.json'):
            t.add(c.out/n,c.key+'/'+n)
        for v in ('tasks','front'):
            for n in ('extrinsics.npz','source.json'):t.add(c.p/v/n,c.key+'/'+v+'/'+n)
    subprocess.run([*SSH,'mkdir -p '+base+' && cd '+base+' && tar xf -'],input=buf.getvalue(),check=True)
    fluid=remote+'/'+c.key+'/'+read(c.p/'liquid.json')['cache_directory']
    subprocess.run([*SSH,'cd '+remote+' && A1_BAKED_SURFACE='+fluid+' A1_SERIES='+base+' A1_RENDERER='+remote+'/fluid_renderer.py python3 render_batch.py '+c.key+' >'+base+'/'+c.key+'/render.log 2>&1'],check=True)
def fetch(c):
    dr=c.out/'rendered';dr.mkdir(exist_ok=True);files={};cams={};sha=read(c.out/'analysis.json')['worker_sha256']
    for v,suf in [('tasks',''),('front','-front')]:
        sub=dr/v;sub.mkdir(exist_ok=True)
        for n in ('input.json','render.json','pair.mp4'):(sub/n).write_bytes(subprocess.check_output([*SSH,'cat '+os.environ.get('KETTLE_RENDER_ROOT',remote+'/kettle-wrap')+'/'+c.key+'/'+v+'/'+n]))
        rec=read(sub/'render.json');assert rec['inputs']==[sha,*c.row['inputs'][v][1:]] and rec['frames']==c.row['frames'] and rec['max_camera_matrix_error']<1e-6 and rec['max_pts_error_s']<.001 and rec['fluid_surface_sha256']==read(c.p/'liquid.json')['geometry_sha256']
        assert hashlib.sha256((sub/'pair.mp4').read_bytes()).hexdigest()==rec['output_sha256']
        files[c.key+suf]=sub/'pair.mp4';cams[v]=dict(frames=rec['frames'],robot_sha256=rec['inputs'][3],video_sha256=rec['output_sha256'])
    composer.CACHE=dr;(dr/'videos').mkdir(exist_ok=True)
    composer.compose(dict(c.row,config={'views':cams}),files)
def promote(c):
    dr=c.out/'rendered';base=dest/'review';v=dr/'videos'/(c.key+'.mp4')
    assert read(v.with_suffix('.json'))['sha256']==hashlib.sha256(v.read_bytes()).hexdigest()
    for name in ('analysis.json','worker.npz','native.json','bilateral.json','view-audit.json'):shutil.copy2(c.out/name,c.p/name)
    shutil.copytree(c.out/'handle-grip',c.p/'handle-grip',dirs_exist_ok=True)
    for view in ('tasks','front'):shutil.copytree(dr/view,base/c.key/view,dirs_exist_ok=True)
    for path in (dr/'videos').glob(c.key+'.*'):shutil.copy2(path,base/'videos'/path.name)
    from validate_video import check
    from visual_review import inspect
    check(base/'videos'/v.name);inspect(c.row)
if __name__=='__main__':
    cmd,side=sys.argv[1:3];c=Kettle(side)
    if cmd=='validate':validate(c,int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]))
    else:{'render':render,'fetch':fetch,'promote':promote}[cmd](c)
