"""Render colour and printed panel markings from the original CAD under calibrated source cameras."""
from pathlib import Path
import sys,json,numpy as np
import cv2
root=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'--allow-root','--/app/useFabricSceneDelegate=false','--/rtx/post/aa/op=0','--/plugins/carb.tasking.plugin/threadCount=4']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','multi_gpu':False,'anti_aliasing':0})
from pxr import Usd,UsdGeom,UsdLux,Gf,Sdf
import omni.usd,omni.replicator.core as rep
def xf(pr,arr):
 q=UsdGeom.Xformable(pr);q.ClearXformOpOrder();q.MakeMatrixXform().Set(Gf.Matrix4d(np.array(arr).T.tolist()))
def run():
 d=root/'stove_heldout/colour';ctx=omni.usd.get_context();ctx.new_stage();st=ctx.get_stage();UsdGeom.SetStageMetersPerUnit(st,1);UsdGeom.SetStageUpAxis(st,UsdGeom.Tokens.z)
 light=UsdLux.DomeLight.Define(st,'/World/Dome');light.CreateIntensityAttr(1050.)
 lamp=UsdLux.DistantLight.Define(st,'/World/Sun');lamp.CreateIntensityAttr(1050.);UsdGeom.Xformable(lamp).AddRotateXYZOp().Set((35.,-25.,15.))
 camera=UsdGeom.Camera.Define(st,'/World/Camera');camera.CreateClippingRangeAttr((.005,50.))
 collector=rep.AnnotatorRegistry.get_annotator('rgb');product=None;dimensions=None
 for side in ['left','right']:
    cfg=json.loads((d/(side+'.json')).read_text());pages=[[],[]]
    for i,rec in enumerate(cfg['rows']):
        existing=[d/(side+'-'+rec['name']+'-'+c['name']+'.jpg') for c in cfg['views']]
        if all(path.is_file() for path in existing):
            for j,path in enumerate(existing):
                card=cv2.resize(cv2.imread(str(path)),(270,180));cv2.putText(card,rec['name'],(6,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,60,245),1);pages[j].append(card)
            continue
        pr=UsdGeom.Xform.Define(st,'/World/Candidate'+str(i)+side).GetPrim();pr.GetReferences().AddReference(rec['asset']);name=str(pr.GetPath())
        for t in range(5):app.update()
        while ctx.get_stage_loading_status()[2]:app.update()
        for j,c in enumerate(cfg['views']):
            mat=np.array(c['root']);mat[:3,:3]*=rec['scale'];xf(pr,mat);xf(st.GetPrimAtPath(name+'/'+rec['link']),rec['link_ops'][j]);xf(camera,c['T']);K=np.array(c['K']);w,h=c['w'],c['h']
            camera.CreateFocalLengthAttr(15.0);camera.CreateHorizontalApertureAttr(15*w/K[0,0]);camera.CreateVerticalApertureAttr(15*h/K[1,1]);camera.CreateHorizontalApertureOffsetAttr(15*(w/2-K[0,2])/K[0,0]);camera.CreateVerticalApertureOffsetAttr(15*(K[1,2]-h/2)/K[1,1])
            if dimensions!=(w,h):
                if product:collector.detach([product.path]);product.destroy()
                product=rep.create.render_product(str(camera.GetPath()),(w,h));collector.attach([product]);dimensions=(w,h)
            for t in range(12):app.update()
            rep.orchestrator.step(rt_subframes=4);rgb=np.asarray(collector.get_data());bgr=np.ascontiguousarray(rgb[:,:,:3][:,:,::-1]);cv2.imwrite(str(d/(side+'-'+rec['name']+'-'+c['name']+'.jpg')),bgr);card=cv2.resize(bgr,(270,180));cv2.putText(card,rec['name'],(6,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,60,245),1);pages[j].append(card)
        pr.SetActive(False)
    for j,arr in enumerate(pages):
        src=cv2.resize(cv2.imread(str(d/(side+cfg['views'][j]['name']+'.jpg'))),(270,180));arr=[src]+arr;sheet=np.full((180*((len(arr)+3)//4),1080,3),255,np.uint8)
        for i,img in enumerate(arr):sheet[i//4*180:(i//4+1)*180,i%4*270:(i%4+1)*270]=img
        cv2.imwrite(str(d/(side+'-'+cfg['views'][j]['name']+'-sheet.jpg')),sheet)
try:run()
except Exception:
 import traceback
 (root/'stove_heldout/colour/render-error.txt').write_text(traceback.format_exc())
 traceback.print_exc()
finally:app.close()
