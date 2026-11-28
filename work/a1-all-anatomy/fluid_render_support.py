import hashlib,json
from pathlib import Path
import numpy as np
from pxr import UsdGeom,UsdShade,Gf,Sdf,Vt
def attach(stage,path,n):
    path=Path(path);r=json.loads((path/'surface.json').read_bytes());assert r['geometry_sha256']==hashlib.sha256((path/'surface.npz').read_bytes()).hexdigest() and r['frames']==n
    z=dict(np.load(path/'surface.npz'));m=UsdGeom.Mesh.Define(stage,'/World/AnatomyReplayLiquid');m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
    pts=m.CreatePointsAttr();idx=m.CreateFaceVertexIndicesAttr();counts=m.CreateFaceVertexCountsAttr()
    mat=UsdShade.Material.Define(stage,'/World/AnatomyFluidMaterial');shader=UsdShade.Shader.Define(stage,'/World/AnatomyFluidMaterial/PreviewSurface');shader.CreateIdAttr('UsdPreviewSurface')
    cfg=r['cfg'];shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*cfg.get('color',[1.,1.,1.])));shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(cfg.get('opacity',1.));shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.12);shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.333)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    def update(i):
        a,b=z['vhead'][i:i+2];c,d=z['ihead'][i:i+2];v=np.ascontiguousarray(z['vertices'][a:b]*.0001+z['origin'],dtype='f')
        pts.Set(Vt.Vec3fArray.FromNumpy(v));idx.Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(z['faces'][c:d],dtype='i')));counts.Set(Vt.IntArray.FromNumpy(np.full((d-c)//3,3,np.int32)))
        if len(v):m.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([v.min(0),v.max(0)],dtype='f')))
    return update,r['geometry_sha256']
