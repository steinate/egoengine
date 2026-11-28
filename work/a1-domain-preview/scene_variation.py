"""Apply visual overrides to the session layer of the two reconstructed Lift2 scenes."""
from pathlib import Path
import hashlib
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

def material(stage, name, file):
    mat=UsdShade.Material.Define(stage,'/DomainPreview/'+name)
    def shader(child,kind):
        s=UsdShade.Shader.Define(stage,mat.GetPath().AppendChild(child))
        s.CreateIdAttr(kind)
        return s
    p=shader('Diffuse','UsdPreviewSurface');p.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.72)
    mat.CreateSurfaceOutput().ConnectToSource(p.ConnectableAPI(),'surface')
    st=shader('UV','UsdPrimvarReader_float2');st.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    tx=shader('Texture','UsdUVTexture')
    tx.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
    tx.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    tx.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat');tx.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
    tx.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),'result')
    p.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(),'rgb')
    return mat

def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,UsdShade.Tokens.strongerThanDescendants)
    assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPath()==mat.GetPath()

def uv(mesh, values):
    attr=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex)
    attr.SetInterpolation(UsdGeom.Tokens.vertex)
    attr.BlockIndices()
    attr.Set(Vt.Vec2fArray.FromNumpy(np.asarray(values,'f4')))
    
def quad(stage,name,vertices,mat,uvs):
    mesh=UsdGeom.Mesh.Define(stage,'/DomainPreview/'+name)
    mesh.CreatePointsAttr(vertices);mesh.CreateFaceVertexCountsAttr([4]);mesh.CreateFaceVertexIndicesAttr([0,1,2,3])
    mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
    uv(mesh,uvs);bind(mesh.GetPrim(),mat)

def apply(stage, settings):
    assets=settings['assets']
    for a in assets.values():
        assert hashlib.sha256(Path(a['path']).read_bytes()).hexdigest()==a['sha256']
    UsdGeom.Xform.Define(stage,'/DomainPreview')
    mats={k:material(stage,k.capitalize()+'Material',assets[k]['path']) for k in ('table','wall','floor')}
    top=stage.GetPrimAtPath('/World/table/Instance/Group_table_top_00')
    if not top: raise ValueError('Unsupported table geometry')
    meshes=[UsdGeom.Mesh(p) for p in Usd.PrimRange(top) if p.IsA(UsdGeom.Mesh)]
    assert meshes
    for m in meshes:
        points=np.asarray(m.GetPointsAttr().Get())
        matrix=np.asarray(m.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        world=points@matrix[:3,:3]+matrix[3,:3]
        uv(m,world[:,:2]/.75);bind(m.GetPrim(),mats['table'])
    old_ground=UsdGeom.Imageable(stage.GetPrimAtPath('/World/Ground'))
    box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(old_ground.GetPrim()).ComputeAlignedRange()
    floor_z=box.GetMax()[2];old_ground.MakeInvisible()
    xy=[(-2.5,-2.5),(2.5,-2.5),(2.5,2.5),(-2.5,2.5)]
    quad(stage,'Floor',[(x,y,floor_z) for x,y in xy],mats['floor'],[(0,0),(4,0),(4,4),(0,4)])
    for i,((a,b),(c,d)) in enumerate(zip(xy,xy[1:]+xy[:1])):
        quad(stage,'Wall'+str(i),[(a,b,floor_z),(c,d,floor_z),(c,d,floor_z+3),(a,b,floor_z+3)],
             mats['wall'],[(0,0),(3,0),(3,2),(0,2)])
    # RTX selects a single dome. Reuse the active one and retain the replay key.
    light=UsdLux.DomeLight.Get(stage,'/World/Fill')
    assert light
    light.CreateIntensityAttr(settings['hdr_intensity'])
    light.CreateExposureAttr(settings['hdr_exposure'])
    light.CreateTextureFileAttr(Sdf.AssetPath(assets['hdr']['path']))
    light.CreateTextureFormatAttr('latlong')
    light.AddRotateZOp().Set(settings['hdr_yaw_deg'])
    return [str(m.GetPath()) for m in meshes]
