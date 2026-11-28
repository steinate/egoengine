"""Render both embodiments from the same calibrated eye in the same Isaac replay."""
import os,sys,json,subprocess,traceback,gc,fcntl,hashlib
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
run=base.parent
tasks=sys.argv[1:]
sys.argv=[sys.argv[0],'--allow-root','--/app/useFabricSceneDelegate=false','--/rtx/post/aa/op=0','--/log/outputStreamLevel=error']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'renderer':'RayTracedLighting','anti_aliasing':0})
from pxr import Usd,UsdGeom,Gf,UsdLux,UsdShade,Sdf
import omni.usd,omni.replicator.core as rep
from PIL import Image
sys.path.insert(0,str(base))
from skin import bind_worker
rep.orchestrator.set_capture_on_play(False)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def render(key):
    dst=Path(os.environ.get('A1_PAIR_STAGE',base))/key;info=json.loads((dst/'fit.json').read_text());kind=info['kind'];token=int(os.stat(dst/'fit.json').st_mtime_ns)
    sources={n:digest(dst/n) for n in ('worker.npz','motion.npz','scene.usda','fit.json')}
    previous=json.loads((dst/'checked.json').read_text()) if (dst/'checked.json').exists() else {}
    if previous.get('inputs')==sources and previous.get('fit_token')==token and (dst/'pair.mp4').is_file() and previous.get('pair_sha256')==digest(dst/'pair.mp4'):return
    d=np.load(dst/'worker.npz');n=len(d['time']);M=d['ego'];ctx=omni.usd.get_context()
    assert ctx.open_stage(str(dst/'scene.usda'));app.update()
    while ctx.get_stage_loading_status()[2]:app.update()
    st=ctx.get_stage();st.SetEditTarget(st.GetSessionLayer())
    if kind=='rigid':
        looks=json.loads((run/'a1-basic-review'/key/'looks.json').read_text())
        for p,tex in looks['textures'].items():
            a=st.GetAttributeAtPath(p)
            if a:a.Set(Sdf.AssetPath(tex))
        model=json.loads((run/'a1-basic-review'/key/'retarget.json').read_text())
        table=st.GetPrimAtPath(model['paths']['00000000000000000000000000000000'])
        m=UsdShade.Material.Define(st,'/World/TableReviewMaterial')
        shader=UsdShade.Shader.Define(st,'/World/TableReviewMaterial/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*looks['table_color']))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.83)
        m.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(table).Bind(m,UsdShade.Tokens.strongerThanDescendants)
    for p in list(st.Traverse()):
        if 'Light' in p.GetTypeName():p.SetActive(False)
    sun=UsdLux.DistantLight.Define(st,'/LayoutSun');sun.CreateIntensityAttr(1450);sun.AddRotateXYZOp().Set((18,-32,-18));sun.CreateAngleAttr(8)
    UsdLux.DomeLight.Define(st,'/LayoutFill').CreateIntensityAttr(640)
    skin=bind_worker(run,st,d)
    cam=UsdGeom.Camera.Define(st,'/World/ReviewEye');cam.AddTransformOp().Set(Gf.Matrix4d(M.T.tolist()));cam.CreateHorizontalApertureAttr(36);cam.CreateVerticalApertureAttr(20.25);cam.CreateFocalLengthAttr(info['ego_focal_mm']);cam.CreateClippingRangeAttr((.015,12.))
    clone=UsdGeom.Xform.Define(st,'/RobotView');clone.GetPrim().GetReferences().AddInternalReference('/World');offset=np.array([150.,0,0]);clone.AddTranslateOp().Set(Gf.Vec3d(*offset))
    if key=='recovery_pick_objects_right_arm':
        center=np.array(info['table_corners']).mean(0)
        for view,shift in [('Human',np.zeros(3)),('Robot',offset)]:
            light=UsdLux.SphereLight.Define(st,'/RoomLight'+view)
            light.AddTranslateOp().Set(Gf.Vec3d(*(center+shift+np.array([-.15,-.35,.92]))))
            light.CreateRadiusAttr(.23);light.CreateIntensityAttr(19000)
            light.GetPrim().CreateAttribute('inputs:enableColorTemperature',Sdf.ValueTypeNames.Bool).Set(False)
    wa=UsdGeom.Imageable(st.GetPrimAtPath('/World/Worker'));ra=UsdGeom.Imageable(st.GetPrimAtPath('/RobotView/Robot'))
    UsdGeom.Imageable(st.GetPrimAtPath('/World/Robot')).MakeInvisible()
    UsdGeom.Imageable(st.GetPrimAtPath('/RobotView/Worker')).MakeInvisible()
    ra.MakeVisible()
    for path,expect in [('/World/Robot','invisible'),('/RobotView/Robot','inherited'),('/World/Worker','inherited'),('/RobotView/Worker','invisible')]:
        assert UsdGeom.Imageable(st.GetPrimAtPath(path)).ComputeVisibility()==expect,path
    a=np.asarray(cam.ComputeLocalToWorldTransform(0)).T;b=np.asarray(UsdGeom.Camera(st.GetPrimAtPath('/RobotView/ReviewEye')).ComputeLocalToWorldTransform(0)).T.copy()
    b[:3,3]-=offset;assert np.max(abs(a-b))<1e-8
    motion=np.load(dst/'motion.npz');tracks=[(st.GetAttributeAtPath(path),motion[name]) for name,path in info['paths'].items()]
    if kind=='cloth':
        stage=Usd.Stage.Open(info['source']);original=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles')).GetPointsAttr();fabric=UsdGeom.Mesh(st.GetPrimAtPath('/World/Cloth')).GetPointsAttr()
    products=[];annot=[]
    for path in ['/RobotView/ReviewEye','/World/ReviewEye']:
        rp=rep.create.render_product(path,(640,360));ann=rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([rp]);products.append(rp);annot.append(ann)
    def pose(i):
        with Sdf.ChangeBlock():
            for attr,values in tracks:attr.Set(Gf.Matrix4d(values[i].T.tolist()))
            if kind=='cloth':fabric.Set(original.Get(int(d['source_frame'][i])+1))
        skin(i)
    def draw(steps=2):
        app.update()
        for _ in range(steps):rep.orchestrator.step(rt_subframes=1,pause_timeline=True,delta_time=0.)
        return np.concatenate([np.asarray(ann.get_data())[:,:,:3] for ann in annot],axis=1)
    pose(0);wa.MakeInvisible();ra.MakeInvisible();bg=draw(6)
    bg=draw(3);left,right=np.split(bg.astype(float),2,axis=1)
    mae=float(np.abs(left-right).mean());bg_std=float(left.std())
    Image.fromarray(bg).resize((640,180)).save(dst/'background.jpg')
    if mae>6 or bg_std<4 or (key=='recovery_pick_objects_right_arm' and left.mean()<40):raise ValueError(('background registration',key,mae,bg_std))
    wa.MakeVisible();ra.MakeVisible()
    indices=sorted(set([0,n//3,n//2,2*n//3,n-1]));sheet=Image.new('RGB',(640,len(indices)*180))
    for j,i in enumerate(indices):
        pose(i);rgb=draw(4);sheet.paste(Image.fromarray(rgb).resize((640,180)),(0,j*180))
    sheet.save(dst/'preview.jpg',quality=90)
    if os.environ.get('LAYOUT_PREVIEW')=='1':return
    pose(0);draw(4)
    ff=run.parent/'egoengine/work/robodojo-human/media-bin/ffmpeg'
    temporary=dst/('pair.'+str(os.getpid())+'.work.mp4')
    p=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x360','-r','30','-i','-','-c:v','libx264','-threads','3','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)],stdin=subprocess.PIPE)
    try:
        for i in range(n):
            pose(i);rgb=draw();p.stdin.write(rgb.tobytes())
            if i%300==0:print('FRAME',key,i,n,flush=True)
    finally:p.stdin.close()
    assert p.wait()==0
    if any(digest(dst/n)!=d for n,d in sources.items()):raise RuntimeError('渲染期间输入已改变')
    temporary.replace(dst/'pair.mp4')
    checked=dst/('checked.'+str(os.getpid())+'.tmp')
    checked.write_text(json.dumps(dict(revision=2,frames=n,inputs=sources,pair_sha256=digest(dst/'pair.mp4'),background_mae_255=mae,background_std=bg_std,camera_matrix_delta=float(np.max(abs(a-b))),fit_token=token,indices=indices)))
    checked.replace(dst/'checked.json')
    # Stage closure releases both annotators together. Individually removing their shared RTX graph is unsafe in Kit 4.1.
    ctx.close_stage();app.update()
    print('DONE',key,mae,flush=True)
for task in tasks:
    try:
        with (Path(os.environ.get('A1_PAIR_STAGE',base))/task/'render.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            render(task)
    except Exception:traceback.print_exc();sys.stderr.flush()
    gc.collect()
sys.stdout.flush();os._exit(0)
