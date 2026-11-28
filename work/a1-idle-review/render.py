"""Isaac 4.1 native Worker with the episode's measured head extrinsics and intrinsics."""
from pathlib import Path
import json,sys,traceback,hashlib,subprocess,os
import numpy as np
from PIL import Image

root=Path(os.environ.get('A1_CAMERA_RENDER_ROOT',Path(__file__).resolve().parent));run=root.parent
args=sys.argv[1:]
sys.argv=[sys.argv[0],'--allow-root','--/app/useFabricSceneDelegate=false','--/rtx/post/aa/op=0','--/app/hydraEngine/waitIdle=true','--/plugins/carb.tasking.plugin/threadCount=4','--/plugins/omni.tbb.globalcontrol/maxThreadCount=4']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','multi_gpu':False,'anti_aliasing':0})
from pxr import Usd,UsdGeom,Gf,Sdf,UsdShade,UsdLux
import omni.usd,omni.replicator.core as rep
sys.path.insert(0,str(run/'a1-layout'))
sys.path.insert(0,str(run/'a1-recorded-camera'))
sys.path.insert(0,str(root))
from worker_skin import bind_worker
rep.orchestrator.set_capture_on_play(False)
ff=run.parent/'egoengine/work/robodojo-human/media-bin/ffmpeg'
ffprobe=ff.with_name('ffprobe')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=1));t.replace(p)
def render(directory):
    m=read(directory/'input.json');z=np.load(directory/'extrinsics.npz')
    T=z['T_world_from_camera_usd'];K=z['K_fx_fy_cx_cy'];n=m['frames']
    worker=Path(m['worker']);signature=[sha(worker),sha(directory/'extrinsics.npz'),sha(Path(m['stage'])),sha(Path(m['robot']))]
    assert signature[0]==m['worker_sha256']
    output=directory/'pair.mp4';receipt=directory/'render.json'
    mesh_mode=m.get('ego_mesh')
    if (mesh_mode is None and not m.get('full_body') and directory.parent.name=='tasks'
            and m['key'] in ('fold_short_shirts','fold_short_pants')):
        mesh_mode='left_sleeve'

    scene_check = Path(m['original'])/'scene-check.json' if m.get('original') else None
    checked_scene = read(scene_check) if not m['layout'] and scene_check and scene_check.is_file() else {}
    moving_link = checked_scene.get('moving_link')
    motion_check = None
    if receipt.exists() and (not moving_link or read(receipt).get('scene_motion', {}).get('link') == moving_link) and output.is_file() and read(receipt).get('inputs')==signature and read(receipt).get('output_sha256')==sha(output) and read(receipt).get('ego_mesh')==mesh_mode and read(receipt).get('sleeve_start')==m.get('sleeve_start') and read(receipt).get('guard_settings')==m.get('worker_guard'):return
    d=dict(np.load(worker));ctx=omni.usd.get_context(); assert ctx.open_stage(m['stage'])
    app.update()
    while ctx.get_stage_loading_status()[2]: app.update()
    st=ctx.get_stage();st.SetEditTarget(st.GetSessionLayer())
    robot=st.GetPrimAtPath('/World/Robot')
    if robot:robot.SetActive(False)
    items=[];fabric=None;src_stage=None
    if m['layout']:
        lay=Path(m['layout']);fit=read(lay/'fit.json');motion=np.load(lay/'motion.npz')
        for name,pat in fit['paths'].items():
            if pat.startswith('/World/Robot/'):continue
            attr=st.GetAttributeAtPath(pat)
            if attr:items.append((attr,motion[name]))
        if fit['kind']=='cloth':
            src_stage=Usd.Stage.Open(fit['source']);cloth=UsdGeom.Mesh(src_stage.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
            fabric=UsdGeom.Mesh(st.GetPrimAtPath('/World/Cloth')).GetPointsAttr()
        if fit['kind']=='rigid':
            for pat,v in read(run/'a1-basic-review'/lay.name/'looks.json')['textures'].items():
                attr=st.GetAttributeAtPath(pat)
                if attr:attr.Set(Sdf.AssetPath(v))
    else:
        sc=Path(m['original'])/'scene-check.json'
        if sc.exists():
            original=Usd.Stage.Open(m['stage'])
            for path in checked_scene['object_matrix_max_abs']:
                prim=original.GetPrimAtPath(path)
                if not prim: raise ValueError(f'Missing tracked prim {path}')
                if moving_link:
                    ops=UsdGeom.Xformable(prim).GetOrderedXformOps()
                    attrs=[op.GetAttr() for op in ops if not op.IsInverseOp() and op.GetAttr().GetNumTimeSamples()]
                else:
                    attrs=[prim.GetAttribute('xformOp:transform:a1Replay')]
                for a in attrs:
                    if not a: continue
                    if a.GetTypeName()!=Sdf.ValueTypeNames.Matrix4d:
                        raise ValueError(f'Unsupported animated transform {a.GetPath()}')
                    items.append((st.GetAttributeAtPath(a.GetPath()),np.stack([np.asarray(a.Get(i)).T for i in range(n)])))
            if moving_link:
                # The paused renderer evaluates at scene time zero. Validate its composed
                # world pose against the original stage at every source frame.
                source_link=UsdGeom.Xformable(original.GetPrimAtPath(moving_link))
                live_link=UsdGeom.Xformable(st.GetPrimAtPath(moving_link))
                expected=np.stack([np.array(source_link.ComputeLocalToWorldTransform(i)) for i in range(n)])
                if np.max(abs(expected-expected[0]))<1e-6: raise ValueError(f'Static registered link {moving_link}')
                motion_check=dict(link=moving_link,verified_frames=0,max_world_matrix_error=0.,
                                  tracked_attributes=[str(attr.GetPath()) for attr,_ in items])
        else:
            motion=np.load(Path(m['original'])/'objects.npz')
            for name,pat in read(Path(m['original'])/'retarget.json')['paths'].items():
                attr=st.GetPrimAtPath(pat).GetAttribute('xformOp:transform:episode')
                if attr:items.append((attr,motion[name]))
    if not items and fabric is None:raise ValueError('no replay object transforms')
    skin=bind_worker(run,st,d,full_body=m.get('full_body',False),forearms_only=mesh_mode=='forearms',left_forearm_only=mesh_mode=='left_forearm',left_sleeve=mesh_mode=='left_sleeve',right_sleeve=mesh_mode=='right_sleeve',sleeve_start=m.get('sleeve_start',.25),both_sleeves=mesh_mode=='both_sleeves')
    surface_receipt=lambda: None
    if "worker_guard" in m:
        from guard import guarded_pose
        skin,surface_receipt=guarded_pose(st,skin,m["worker_guard"],T,directory)
    if "front_surface" in m:
        from front_skin import keep_surface_correction
        skin=keep_surface_correction(run,st,d,skin,m["front_surface"])
    # Fixed symmetric USD projection plus a calibrated off-axis crop. This also
    # covers non-square pixel scales without relying on RTX aperture-offset support.
    W,H=640,360
    fpx=float(K[:,0].max())
    rx=np.max(np.maximum(K[:,2],W-K[:,2])*fpx/K[:,0])
    ry=np.max(np.maximum(K[:,3],H-K[:,3])*fpx/K[:,1])
    w=int(np.ceil((rx+2)/8))*16;h=int(np.ceil((ry+2)/8))*16
    centered=np.allclose(K,[fpx,fpx,320,180])
    if centered:w,h=W,H
    assert w<=1600 and h<=1000,(w,h)
    cam=UsdGeom.Camera.Define(st,'/World/RecordedHeadReview')
    op=cam.AddTransformOp();cam.CreateFocalLengthAttr(20.)
    cam.CreateHorizontalApertureAttr(20*w/fpx);cam.CreateVerticalApertureAttr(20*h/fpx)
    cam.CreateClippingRangeAttr((.015,1000))
    if not any('Light' in p.GetTypeName() for p in st.Traverse()):
        UsdLux.DomeLight.Define(st,'/CameraReplayFill').CreateIntensityAttr(750)
        sun=UsdLux.DistantLight.Define(st,'/CameraReplaySun');sun.CreateIntensityAttr(1300);sun.AddRotateXYZOp().Set((22,-30,-18))
    rp=rep.create.render_product(str(cam.GetPath()),(w,h));ann=rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([rp])
    verify_fabric = fabric is not None
    fabric_trace = hashlib.sha256()
    def pose(i):
        with Sdf.ChangeBlock():
            for attr,arr in items:attr.Set(Gf.Matrix4d(arr[i].T.tolist()))
            if fabric is not None:fabric.Set(cloth.Get(int(d['source_frame'][i])+1))
            op.Set(Gf.Matrix4d(T[i].T.tolist()))
        if motion_check is not None:
            actual=np.asarray(live_link.ComputeLocalToWorldTransform(Usd.TimeCode(0)))
            error=float(np.max(np.abs(actual-expected[i])))
            if not np.isfinite(error) or error>1e-6:
                raise ValueError(f'Frame {i}: {moving_link} differs from the source by {error}')
            motion_check['verified_frames']=max(motion_check['verified_frames'],i+1)
            motion_check['max_world_matrix_error']=max(error,motion_check['max_world_matrix_error'])
        skin(i)
    def frame(i):
        rep.orchestrator.step(rt_subframes=1,pause_timeline=True,delta_time=0.)
        pix=np.asarray(ann.get_data())
        assert pix.shape[:2]==(h,w)
        fx,fy,cx,cy=K[i]
        ax,ay=fpx/fx,fpx/fy
        img=Image.fromarray(np.ascontiguousarray(pix[:,:,:3]))
        if centered:return img
        return img.transform((W,H),Image.Transform.AFFINE,(ax,0,w/2-cx*ax,0,ay,h/2-cy*ay),Image.Resampling.BILINEAR)
    def read_output():
        info=json.loads(subprocess.check_output([ffprobe,'-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,r_frame_rate:frame=best_effort_timestamp_time','-of','json',str(tmp)]))
        s=info['streams'][0]; times=np.array([float(f['best_effort_timestamp_time']) for f in info['frames']])
        assert int(s['nb_frames'])==n and (s['width'],s['height'])==(2*W,H) and len(times)==n
        err=np.max(abs(times-(z['timestamp_s']-z['timestamp_s'][0])))
        assert err<.001,err
        return float(err)
    tmp=directory/'pair.work.mp4';enc=None
    try:
        pose(0)
        for _ in range(4):first=frame(0)
        enc=subprocess.Popen([str(ff),'-v','error','-nostdin','-y','-threads','2','-r','30','-i',m['robot'],'-f','rawvideo','-pix_fmt','rgb24','-video_size','640x360','-framerate','30','-i','pipe:0','-filter_complex_threads','2','-filter_complex','[0:v]scale=640:360,setsar=1,settb=1/30,setpts=N[l];[1:v]setsar=1,settb=1/30,setpts=N[r];[l][r]hstack=shortest=1','-an','-r','30','-fps_mode','cfr','-c:v','libx264','-threads','3','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
        samples=sorted({0,n//3,2*n//3,n-1});sheet=Image.new('RGB',(320,180*len(samples)));err=0.
        for i in range(n):
            pose(i);im=frame(i)
            if verify_fabric:
                source_points = np.asarray(cloth.Get(int(d['source_frame'][i]) + 1))
                replay_points = np.asarray(fabric.Get())
                assert np.array_equal(source_points, replay_points), (m['key'],i)
                fabric_trace.update(replay_points.tobytes())
            actual=np.asarray(cam.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            err=max(err,float(np.max(np.abs(T[i]-actual))))
            if i in samples:sheet.paste(im.resize((320,180)),(0,180*samples.index(i)))
            enc.stdin.write(im.tobytes())
        enc.stdin.close();assert enc.wait()==0
        assert err<1e-7 and np.asarray(sheet).std()>4
        ptserr=read_output()
        tmp.replace(output)
        write(receipt,dict(key=m['key'],guard_settings=m.get("worker_guard"),external_surface=surface_receipt(),ego_mesh=mesh_mode,sleeve_start=m.get('sleeve_start'),cloth_points_sha256=fabric_trace.hexdigest() if verify_fabric else None,inputs=signature,output_sha256=sha(output),frames=n,max_camera_matrix_error=err,max_pts_error_s=ptserr,**({'scene_motion':motion_check} if motion_check else {}),scene_tracks=len(items),intrinsics='per-frame pinhole; symmetric overscan and off-axis crop'))
        (directory/'error.log').unlink(missing_ok=True)
        print('PAIRED',m['key'],n,flush=True)
    finally:
        if enc and enc.poll() is None:enc.kill();enc.wait()
        ann.detach([rp.path]);rp.destroy();ctx.close_stage();app.update()
if not args:args=sorted(d.parent.name for d in (root/'tasks').glob('*/input.json'))
for key in args:
    dr=(root/key) if '/' in key else root/'tasks'/key
    try:render(dr)
    except Exception:
        (dr/'error.log').write_text(traceback.format_exc());print('FAILED',key,traceback.format_exc(),flush=True)
sys.stdout.flush();os._exit(0)
