from pathlib import Path
import sys
import numpy as np
from omni.isaac.kit import SimulationApp
sys.argv=[sys.argv[0],'--allow-root']
app=SimulationApp({'headless':True})
from pxr import Usd,UsdGeom,UsdSkel
root=Path(__file__).resolve().parent
stage=Usd.Stage.Open(str(root.parent/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'))
sk=UsdSkel.Skeleton(stage.GetPrimAtPath('/Worker/Worker'))
body=stage.GetPrimAtPath('/Worker/CC_Base_Body/CC_Base_Body/CC_Base_Body')
mesh=UsdGeom.Mesh(body)
cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(stage.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate)
skin=cache.GetSkinningQuery(body)
idx,wt=skin.ComputeJointInfluences()
w=np.asarray(wt).reshape(-1,skin.GetNumInfluencesPerComponent())
names=list(sk.GetJointsAttr().Get())
ids=np.array([names.index(k) for k in skin.GetJointOrder() or names])[np.asarray(idx).reshape(w.shape)]
short=[str(k).split('/')[-1] for k in names]
geom=np.asarray(skin.GetGeomBindTransform()).T
v=np.asarray(mesh.GetPointsAttr().Get())@geom[:3,:3].T+geom[:3,3]
inv=np.linalg.inv(np.asarray(sk.GetBindTransformsAttr().Get()).transpose(0,2,1))
offset=((inv[ids,:3,:3]@v[:,None,:,None])[...,0]+inv[ids,:3,3])*.01
idx=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());sizes=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
faces=[]
for n,end in zip(sizes,np.cumsum(sizes)):
    face=idx[end-n:end]
    faces.extend((face[0],face[i],face[i+1]) for i in range(1,n-1))
faces=np.array(faces)
for side in 'LR':
    dom=ids[np.arange(len(w)),w.argmax(1)]
    hand_names={side+"_Hand"}|{side+"_"+finger+str(n) for finger in ("Index","Mid","Thumb","Ring","Pinky") for n in (1,2,3)}
    keep=np.flatnonzero([short[j] in hand_names for j in dom])
    tri=faces[np.isin(faces,keep).all(1)]
    np.savez_compressed(root/('skin-'+side+'.npz'),ids=ids[keep],weights=w[keep],offset=offset[keep],tri=np.searchsorted(keep,tri))
app.close()
