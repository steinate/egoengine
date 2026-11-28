"""Render original animated cloth points and Worker using Isaac Sim 4.1."""
from pathlib import Path
import sys,os,json,subprocess,traceback
import numpy as np
base=Path(__file__).resolve().parent
run=base.parent
tasks=sys.argv[1:]
sys.argv=[sys.argv[0],'--allow-root','--/app/useFabricSceneDelegate=false','--/app/hydraEngine/waitIdle=true','--/rtx/post/aa/op=0']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'renderer':'RayTracedLighting','anti_aliasing':0})
from pxr import Usd,UsdGeom,UsdSkel,UsdLux,UsdShade,Vt,Gf,Sdf
import omni.usd
import omni.replicator.core as rep
from scipy.spatial.transform import Rotation
from PIL import Image
rep.orchestrator.set_capture_on_play(False)
def render(task):
    dest=base/task
    info=json.loads((dest/'retarget.json').read_text())
    data=np.load(dest/'worker.npz'); local=data['local']; count=len(local)
    rigid=info.get('kind')=='rigid'
    if rigid:
        ctx=omni.usd.get_context()
        assert ctx.open_stage(info['asset'])
        app.update()
        while ctx.get_stage_loading_status()[2]:app.update()
        scene=ctx.get_stage();scene.SetEditTarget(scene.GetSessionLayer())
        tracks=np.load(dest/'objects.npz')
        actors=[(name,scene.GetPrimAtPath(path).GetAttribute('xformOp:transform:episode'),tracks[name]) for name,path in info['paths'].items()]
        looks=json.loads((dest/'looks.json').read_text())
        for path,texture in looks['textures'].items():
            attr=scene.GetAttributeAtPath(path)
            if attr:attr.Set(Sdf.AssetPath(texture))
        table_prim=scene.GetPrimAtPath(info['paths'].get('00000000000000000000000000000000','/World/table'))
        material=UsdShade.Material.Define(scene,'/World/TableReviewMaterial')
        surface=UsdShade.Shader.Define(scene,'/World/TableReviewMaterial/Surface')
        surface.CreateIdAttr('UsdPreviewSurface')
        surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*looks['table_color']))
        surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.83)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(table_prim).Bind(material,UsdShade.Tokens.strongerThanDescendants)
    else:
        ctx=omni.usd.get_context();ctx.new_stage();app.update()
        scene=ctx.get_stage();UsdGeom.SetStageUpAxis(scene,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(scene,1.)
        world=UsdGeom.Xform.Define(scene,'/World')
        source=Usd.Stage.Open(info['asset'])
        original=UsdGeom.Mesh(source.GetPrimAtPath('/root/model/triangles'))
        fabric=UsdGeom.Mesh.Define(scene,'/World/Cloth')
        fabric.CreateFaceVertexCountsAttr(original.GetFaceVertexCountsAttr().Get(1))
        fabric.CreateFaceVertexIndicesAttr(original.GetFaceVertexIndicesAttr().Get(1))
        fabric.CreateDoubleSidedAttr(True)
        # Match the fabric swatches visible in the released head-camera clips.
        colors={'fold_short_pants':(.064,.087,.018),'fold_towels':(.13,.008,.007),'fold_short_shirts':(.009,.017,.019)}
        fabric.CreateDisplayColorAttr([colors[task]])
        mat=UsdShade.Material.Define(scene,'/World/FabricMaterial')
        shader=UsdShade.Shader.Define(scene,'/World/FabricMaterial/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colors[task]))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.96)
        shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(fabric.GetPrim()).Bind(mat)
        src_table=UsdGeom.Mesh(source.GetPrimAtPath('/root/model/shapes/shape_27/instance_0'))
        table=UsdGeom.Mesh.Define(scene,'/World/Table')
        for a in ['points','faceVertexCounts','faceVertexIndices']:
            table.GetPrim().GetAttribute(a).Set(src_table.GetPrim().GetAttribute(a).Get(1))
        table_mat=UsdShade.Material.Define(scene,'/World/WorktopMaterial')
        table_surface=UsdShade.Shader.Define(scene,'/World/WorktopMaterial/Surface')
        table_surface.CreateIdAttr('UsdPreviewSurface')
        table_surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.019,.016,.012))
        table_surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.42)
        table_mat.CreateSurfaceOutput().ConnectToSource(table_surface.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(table.GetPrim()).Bind(table_mat)
        top=table.AddTransformOp()
    sun=UsdLux.DistantLight.Define(scene,'/World/Key')
    sun.CreateIntensityAttr(1100 if rigid else 1900);sun.ClearXformOpOrder();sun.AddRotateXYZOp().Set((24,-35,-30))
    UsdLux.DomeLight.Define(scene,'/World/Fill').CreateIntensityAttr(360 if rigid else 520)
    root=run/'task-pairs/hang_cup/seed-43-explicit/human/skin-cache'
    bind=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'))
    sk=UsdSkel.Skeleton(bind.GetPrimAtPath('/Worker/Worker'))
    ani=UsdSkel.Animation.Define(bind,'/Worker/FramePose')
    joints=sk.GetJointsAttr().Get();ani.CreateJointsAttr(joints);ani.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1.)]*len(joints)))
    translations=ani.CreateTranslationsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local[0,:,:3,3]*100)))
    rotations=ani.CreateRotationsAttr(Vt.QuatfArray([Gf.Quatf(1.)]*len(joints)))
    for p in [sk.GetPrim(),bind.GetPrimAtPath('/Worker')]:
        UsdSkel.BindingAPI.Apply(p).CreateAnimationSourceRel().SetTargets([ani.GetPath()])
    cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(bind.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate)
    query=cache.GetSkelQuery(sk);w=data['world_transform'].copy();w[:3,:3]*=.01
    av=UsdGeom.Xform.Define(scene,'/World/Worker');av.AddTransformOp().Set(Gf.Matrix4d(w.T.tolist()))
    av.GetPrim().GetReferences().AddReference(str(root/'visual-template.usdc'),'/Worker')
    meshes=[]
    for path in json.loads((root/'manifest.json').read_text())['mesh_paths']:
        old=bind.GetPrimAtPath(path);m=UsdGeom.Mesh(old);out=UsdGeom.Mesh(scene.GetPrimAtPath('/World'+path))
        if not any(s in path for s in ['CC_Base_Body','Field_Jacket','V_Neck_Scrub_Shirt']):
            out.MakeInvisible();continue
        skin=cache.GetSkinningQuery(old);idx,weights=skin.ComputeJointInfluences();num=skin.GetNumInfluencesPerComponent()
        order=list(skin.GetJointOrder() or joints);bones=np.asarray([any(x in str(j).split('/')[-1] for x in ['Upperarm','Forearm','Thumb','Index','Mid','Ring','Pinky','Hand']) for j in order])
        arm=(bones[np.array(idx).reshape(-1,num)]*np.array(weights).reshape(-1,num)).sum(1)>.26
        ii=np.array(m.GetFaceVertexIndicesAttr().Get(),copy=True);nn=np.asarray(m.GetFaceVertexCountsAttr().Get());start=np.cumsum(np.r_[0,nn[:-1]])
        keep=np.maximum.reduceat(arm[ii],start)
        mask=np.repeat(~keep,nn);ii[mask]=np.repeat(ii[start],nn)[mask];out.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(ii.astype('i4')))
        triangles=[]
        for k in range(1,nn.max()-1):
            b=start[(nn>k+1)&keep];triangles.append(np.stack([ii[b],ii[b+k],ii[b+k+1]],1))
        tri=np.concatenate(triangles)
        if not len(tri):
            out.MakeInvisible();continue
        mat=np.array(UsdGeom.Xformable(sk.GetPrim()).ComputeLocalToWorldTransform(0)*UsdGeom.Xformable(old).ComputeLocalToWorldTransform(0).GetInverse())
        out.SetNormalsInterpolation('vertex')
        meshes.append((skin,m.GetPointsAttr().Get(),out,mat,tri))
    camera=UsdGeom.Camera.Define(scene,'/World/Eye');camera.AddTransformOp().Set(Gf.Matrix4d(data['ego'].T.tolist()))
    camera.CreateHorizontalApertureAttr(36);camera.CreateVerticalApertureAttr(20.25);camera.CreateFocalLengthAttr(info['ego_focal_mm']);camera.CreateClippingRangeAttr((.02,20.))
    rp=rep.create.render_product(str(camera.GetPath()),(640,360));ann=rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([rp])
    qs=Rotation.from_matrix(local[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(count,len(joints),4)
    def pose(i):
        source_frame=int(data['source_frame'][i])+1
        with Sdf.ChangeBlock():
            if rigid:
                for name,attr,M in actors:
                    attr.Set(Gf.Matrix4d(M[i].T.tolist()))
            else:
                fabric.GetPointsAttr().Set(original.GetPointsAttr().Get(source_frame));top.Set(UsdGeom.Xformable(src_table).ComputeLocalToWorldTransform(source_frame))
            rotations.Set(Vt.QuatfArray([Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))) for q in qs[i]]))
            translations.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local[i,:,:3,3]*100)))
        transforms=query.ComputeSkinningTransforms()
        assert np.max(np.abs(np.asarray(transforms)-np.eye(4)))>1, "Worker skinning returned rest pose"
        with Sdf.ChangeBlock():
            for skin,points,out,mat,tri in meshes:
                v=Vt.Vec3fArray(points);assert skin.ComputeSkinnedPoints(transforms,v)
                v=np.asarray(v)@mat[:3,:3]+mat[3,:3];faces=v[tri];fn=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
                normals=np.stack([np.bincount(tri.T.ravel(),np.tile(fn[:,j],3),minlength=len(v)) for j in range(3)],1)
                normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-10)
                out.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v.astype('f4')));out.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype('f4')))
                out.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([v.min(0),v.max(0)],dtype='f4')))
        if rigid:
            for name,attr,M in actors:
                assert np.max(abs(np.asarray(UsdGeom.Xformable(attr.GetPrim()).ComputeLocalToWorldTransform(0)).T-M[i]))<1e-7,name
        else:
            assert np.array_equal(fabric.GetPointsAttr().Get(),original.GetPointsAttr().Get(source_frame))
    def take(i):
        pose(i);app.update()
        # RTX and the host annotator buffer independently. Flush both on the same pose.
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=2,pause_timeline=True,delta_time=0.)
        return np.ascontiguousarray(np.asarray(ann.get_data())[:,:,:3])
    for _ in range(3):take(0)
    ix=sorted({0, count//4,count//2,count-1})
    samples=[Image.fromarray(take(j)).resize((320,180)) for j in ix]
    sheet=Image.new('RGB',(640,360))
    for k,img in enumerate(samples):sheet.paste(img,(k%2*320,k//2*180))
    sheet.save(dest/'preview.jpg')
    for _ in range(2):take(0)
    ff=run.parent/'egoengine/work/robodojo-human/media-bin/ffmpeg'
    proc=subprocess.Popen([str(ff),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-threads','3',str(dest/'writing.mp4')],stdin=subprocess.PIPE)
    for i in range(count):
        proc.stdin.write(take(i).tobytes())
        if i%250==0:print('FRAME',task,i,count,flush=True)
    proc.stdin.close();assert proc.wait()==0
    (dest/'writing.mp4').replace(dest/'ego.mp4')
    (dest/'render.json').write_text(json.dumps(dict(frames=count,readback_passes=3,restored_looks=rigid,mesh_max_abs=None if rigid else 0,world_matrix_error_bound=1e-7 if rigid else None,fixed_eye=True,source=info['asset'],worker_sha256=info['worker_sha256']),indent=2))
    ann.detach([rp.path]);rp.destroy();print('FINISHED',task,flush=True)
try:
    for task in tasks:render(task)
    sys.stdout.flush();os._exit(0)
except BaseException:
    traceback.print_exc();sys.stderr.flush();os._exit(1)
