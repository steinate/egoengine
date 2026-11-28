"""Recover the demonstrated grasp region from the replayed two gripper meshes."""
from pathlib import Path
import json,sys
import numpy as np
from pxr import Usd,UsdGeom
from scipy.spatial.transform import Rotation
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');D=R/'a1-generic-parcel';sys.path.insert(0,str(R/'a1-slender-grip'))
from audit import field_data
_,sdf=field_data(R/'a1-hoi-quality/pick_the_package_on_conveyor/objects/package_0/field.npz')
for ep in sys.argv[1:]:
 p=D/'pick_the_package_on_conveyor'/ep;z=np.load(p/'trajectory.npz');stage=Usd.Stage.Open(str(p/'replay.usdc'))
 gap=z['states.left_gripper.position'].ravel();start=int(np.flatnonzero(gap<.084)[0]);frames=np.arange(start,min(start+12,len(gap)),2);rows=[]
 for f in frames:
  pos=z['package_0/translation'][f];rot=Rotation.from_quat(z['package_0/orientation'][f][[1,2,3,0]]).as_matrix();pads=[]
  for k in [7,8]:
   points=[]
   for prim in Usd.PrimRange(stage.GetPrimAtPath(f'/World/Robot/lift2/lift2/fl/link{k}')):
    if not prim.IsA(UsdGeom.Mesh):continue
    xyz=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get());T=np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(int(f))).T
    points.append((xyz@T[:3,:3].T+T[:3,3]-pos)@rot*1000)
   pts=np.vstack(points);distance=sdf(pts);ids=np.argsort(abs(distance))[:8];pads.append({'local_point_m':(np.median(pts[ids],axis=0)/1000).tolist(),'surface_gap_mm':float(np.median(abs(distance[ids])))})
  rows.append({'frame':int(f),'pads':pads})
 anchors=np.median(np.array([[pad['local_point_m'] for pad in row['pads']] for row in rows]),axis=0)
 result={'method':'Median of 8 nearest object-surface vertices on each replayed finger mesh, sampled over first 12 closed frames','frames':frames.tolist(),'anchors_object_local_m':anchors.tolist(),'center_object_local_m':anchors.mean(0).tolist(),'samples':rows,'region_radius_m':.025}
 (p/'robot-contact.json').write_text(json.dumps(result,indent=2));print(ep,result['anchors_object_local_m'],result['center_object_local_m'],[x['surface_gap_mm'] for x in rows[0]['pads']])
