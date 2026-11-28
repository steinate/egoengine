"""Evaluate the scan's native weighted arm meshes in the episode world frame."""
import hashlib
import numpy as np
from pxr import UsdGeom,UsdShade,Sdf,Vt,Gf

def bind(stage, directory, assets, config):
    rig=np.load(assets/'rig.npz')
    weights=rig['weights'];v=rig['vertices'];faces=rig['tri'].astype('i4')
    animated=np.load(directory/'pose.npz')['matrices']
    assert len(animated)==config['frames']
    mesh=UsdGeom.Mesh.Define(stage,'/World/Renderpeople/Arms')
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.flatten()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,'i4')))
    mesh.CreateSubdivisionSchemeAttr('none')
    texcoord=UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
    texcoord.Set(Vt.Vec2fArray.FromNumpy(rig['uv'].reshape(-1,2).astype('f4')))
    mat=UsdShade.Material.Define(stage,'/World/Renderpeople/Surface')
    def shader(name,identifier):
        node=UsdShade.Shader.Define(stage,mat.GetPath().AppendChild(name))
        node.CreateIdAttr(identifier)
        return node
    p=shader('SkinAndCloth','UsdPreviewSurface')
    mat.CreateSurfaceOutput().ConnectToSource(p.ConnectableAPI(),'surface')
    st=shader('UV','UsdPrimvarReader_float2')
    st.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    def texture(name,file,channel,prop,kind,srgb=False):
        q=shader(name,'UsdUVTexture')
        q.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(assets/file)))
        q.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if srgb else 'raw')
        q.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),'result')
        if prop=='normal':
            q.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1))
            q.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
        q.CreateOutput(channel,kind)
        p.CreateInput(prop,kind).ConnectToSource(q.ConnectableAPI(),channel)
    texture('Diffuse','diffuse.jpg','rgb','diffuseColor',Sdf.ValueTypeNames.Color3f,True)
    texture('Normal','normal.jpg','rgb','normal',Sdf.ValueTypeNames.Normal3f)
    texture('Roughness','roughness.jpg','r','roughness',Sdf.ValueTypeNames.Float)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    mesh.SetNormalsInterpolation('vertex')
    src=np.c_[v,np.ones(len(v))]
    # Only evaluate nonzero bone weights at a vertex.
    rows,cols=np.nonzero(weights);rows=rows.astype('i4')
    weighted=src[rows]*weights[rows,cols,None]
    def pose(i):
        contrib=(animated[i,cols,:3]@weighted[:,:,None])[:,:,0]
        xyz=np.stack([np.bincount(rows,weights=c,minlength=len(v)) for c in contrib.T],1)
        t=xyz[faces];fn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        normal=np.stack([np.bincount(faces.T.ravel(),weights=np.tile(c,3),minlength=len(v)) for c in fn.T],1)
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-10)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz.astype('f4')))
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normal.astype('f4')))
        mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([xyz.min(0),xyz.max(0)],'f4')))
    return pose
