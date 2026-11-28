"""Render native Worker in isolation in the two original garment cameras."""
from pathlib import Path
import sys,os
import numpy as np
folder=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'--allow-root','--/app/useFabricSceneDelegate=false','--/rtx/post/aa/op=0','--/app/hydraEngine/waitIdle=true','--/plugins/carb.tasking.plugin/threadCount=4','--/app/hydraEngine/enableMaterialLoading=true']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','multi_gpu':False,'anti_aliasing':0})
import omni.usd,omni.replicator.core as rep
from pxr import UsdGeom,UsdLux,Gf
sys.path.insert(0,str(folder))
from worker_skin import bind_worker
rep.orchestrator.set_capture_on_play(False)
z=np.load(folder/'extrinsics.npz');K=z['K_fx_fy_cx_cy'];T=z['T_world_from_camera_usd']
for key in ['fold_short_shirts','fold_short_pants']:
    data=dict(np.load(folder/(key+'.npz')))
    for restricted in (False,True):
        ctx=omni.usd.get_context();ctx.new_stage();st=ctx.get_stage();UsdGeom.SetStageUpAxis(st,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(st,1)
        pose=bind_worker(folder,st,data,left_forearm_only=restricted);camera=UsdGeom.Camera.Define(st,'/World/Camera');op=camera.AddTransformOp();camera.CreateFocalLengthAttr(20.);camera.CreateHorizontalApertureAttr(20.*640/K[0,0]);camera.CreateVerticalApertureAttr(20.*360/K[0,1]);camera.CreateClippingRangeAttr((.015,1000));light=UsdLux.DomeLight.Define(st,'/World/Light');light.CreateIntensityAttr(800)
        rp=rep.create.render_product(camera.GetPath().pathString,(640,360));ann=rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([rp])
        for i in [0,110,300,620,1000,1199]:
            pose(i);op.Set(Gf.Matrix4d(T[i].T.tolist()))
            for _ in range(5 if i==0 else 2):
                app.update();rep.orchestrator.step(rt_subframes=1,pause_timeline=True,delta_time=0.)
            im=np.asarray(ann.get_data());assert im.shape[:2]==(360,640) and im.std()>5;(folder/(key+'-'+str(int(restricted))+'-'+str(i)+'.ppm')).write_bytes(b'P6\n640 360\n255\n'+im[:,:,:3].tobytes())
        ann.detach([rp.path]);rp.destroy();ctx.close_stage();app.update()
print('Both meshes and camera poses rendered.',flush=True);os._exit(0)
