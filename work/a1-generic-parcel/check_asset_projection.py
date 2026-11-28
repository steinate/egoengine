from pathlib import Path
import numpy as np,json,subprocess
from PIL import Image,ImageDraw
from pxr import Usd,UsdGeom
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');D=R/'a1-generic-parcel';p=D/'pick_the_package_on_conveyor/episode_000016';z=np.load(p/'trajectory.npz');src=json.loads((p/'episode.json').read_text());frame=300
ff=R.parent/'egoengine/work/robodojo-human/media-bin/ffmpeg';subprocess.run([str(ff),'-v','error','-y','-i',src['release_video'],'-vf',f'select=eq(n\\,{frame})','-frames:v','1',str(D/'source-contact.jpg')],check=True)
source=Image.open(D/'source-contact.jpg');out=Image.new('RGB',(640,360*3));K=np.diag([.5,.5,1])@z['K_head'];C=np.linalg.inv(z['camera2env_head'][frame]);P=np.eye(4);P[:3,:3]=Rotation.from_quat(z['package_0/orientation'][frame][[1,2,3,0]]).as_matrix();P[:3,3]=z['package_0/translation'][frame]
for asset in range(3):
 path=f'/sim-oss/myData-A1/sim/official_sim_assets/long_horizon/conveyor_food/package/package_{asset}/Aligned_obj.usd';s=Usd.Stage.Open(path);prim=next(p for p in s.Traverse() if p.GetName()=='Aligned');T=np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
 pts=[]
 for m in Usd.PrimRange(prim):
  if m.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(m).ComputeVisibility()!='invisible':
   Q=np.linalg.inv(T)@np.array(UsdGeom.Xformable(m).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T;v=np.asarray(UsdGeom.Mesh(m).GetPointsAttr().Get());pts.append(v@Q[:3,:3].T+Q[:3,3])
 v=np.vstack(pts);W=C@P;camera=(v@W[:3,:3].T+W[:3,3])*[1,-1,-1];uv=camera@K.T;uv=uv[:,:2]/uv[:,2,None];h=ConvexHull(uv);im=source.copy();draw=ImageDraw.Draw(im);draw.line([tuple(v) for v in uv[h.vertices]]+[tuple(uv[h.vertices[0]])],fill=(255,0,0),width=3);draw.text((10,10),f'asset package_{asset}',fill='red');out.paste(im,(0,asset*360));print(asset,v.min(0),v.max(0))
out.save(D/'asset-projection.jpg')
