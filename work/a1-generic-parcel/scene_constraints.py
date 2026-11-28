"""Extract the task's support plane from the replay asset, not episode frame overrides."""
import json,sys
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run/a1-generic-parcel/pick_the_package_on_conveyor')
for ep in sys.argv[1:]:
 p=R/ep;z=np.load(p/'trajectory.npz');s=Usd.Stage.Open(str(p/'replay.usdc'));cache=UsdGeom.BBoxCache(Usd.TimeCode(0),['default','render'])
 obj=z['package_0/translation'][0];robot=z['robot2env_pose'][0,:3,3];candidates=[]
 for prim in Usd.PrimRange(s.GetPrimAtPath('/World/conveyor')):
  if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':continue
  box=cache.ComputeWorldBound(prim).ComputeAlignedRange();lo=np.array(box.GetMin());hi=np.array(box.GetMax());extent=hi-lo
  if extent[2]<.08 and extent[0]>1 and extent[1]>.15 and np.all(obj[:2]>=lo[:2]) and np.all(obj[:2]<=hi[:2]) and 0<obj[2]-hi[2]<.15:
   candidates.append((np.prod(extent[:2]),str(prim.GetPath()),lo,hi))
 if not candidates:raise RuntimeError('No conveyor support plane under package')
 _,path,lo,hi=min(candidates,key=lambda x:x[0])
 if not robot[1]<lo[1]:raise RuntimeError('Unsupported task orientation; reject instead of assuming a new side')
 # Include the outer platform lip, when it overlaps the selected belt plane.
 edge=lo[1]
 for prim in Usd.PrimRange(s.GetPrimAtPath('/World/conveyor')):
  if 'platform' in str(prim.GetPath()) and prim.IsA(UsdGeom.Mesh):
   b=cache.ComputeWorldBound(prim).ComputeAlignedRange();a=np.array(b.GetMin());c=np.array(b.GetMax())
   if abs(c[2]-hi[2])<.02:edge=min(edge,a[1])
 d={'support_prim':path,'support_bounds':[lo.tolist(),hi.tolist()],'support_z':float(hi[2]),'near_edge_y':float(edge),'robot_position':robot.tolist(),'task_forward':[0,1,0],'torso_front_clearance_m':.15,'max_body_forward_compensation_m':.03,'shoulder_above_surface_m':[.38,.58]}
 (p/'scene-constraints.json').write_text(json.dumps(d,indent=2));print(ep,d)
