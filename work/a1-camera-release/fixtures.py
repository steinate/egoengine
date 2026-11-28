"""Find the source tabletop or conveyor support and its horizontal principal edges."""
from pathlib import Path
import json,sys,numpy as np
from pxr import Usd,UsdGeom
from scipy.spatial import ConvexHull
root=Path(__file__).resolve().parent;run=root.parent
sys.path[:0]=[str(run/'a1-joint-replan/code'),str(run/'a1-sort-posture')]
from verify import triangles
def table_points(m):
 if m.get('layout'):
  fit=json.loads((Path(m['layout'])/'fit.json').read_text());corners=np.asarray(fit.get('table_corners',[]))
  if corners.shape==(4,3):return corners,'registered tabletop corners'
 stage=Usd.Stage.Open(m['stage']);world=stage.GetPrimAtPath('/World')
 pts=[]
 for p in Usd.PrimRange(world):
  name=p.GetName().lower()
  if not any(v in name for v in ('table','desk','conveyor','countertop','worktop','bench')):continue
  if any(t in str(p.GetPath()).lower() for t in ('/robot','/looks','/material','/worker','/tableware','/table_waste')):continue
  if any(str(p.GetPath()).startswith(path+'/') for path,_ in pts):continue
  try:
   v=triangles(p).reshape(-1,3);mat=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T;v=v@mat[:3,:3].T+mat[:3,3]
   if np.ptp(v[:,:2],axis=0).min()>.27:pts.append((str(p.GetPath()),v))
  except (ValueError,RuntimeError):continue
 if not pts:raise ValueError('missing support geometry: '+str([p.GetName() for p in world.GetChildren()]))
 p,v=max(pts,key=lambda e:np.prod(np.ptp(e[1][:,:2],axis=0)))
 z=v[:,2].max();v=v[v[:,2]>z-.007]
 h=ConvexHull(v[:,:2]);return v[h.vertices],p
def rectangle(points):
 H=points[ConvexHull(points[:,:2]).vertices,:2];edges=np.roll(H,-1,axis=0)-H;best=None
 for delta in edges:
  edge=delta/np.linalg.norm(delta);Q=np.stack([edge,[-edge[1],edge[0]]],1);local=H@Q;lo=local.min(0);hi=local.max(0);area=np.prod(hi-lo)
  if best is None or area<best[0]:best=area,np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])@Q.T
 return np.c_[best[1],np.repeat(np.median(points[:,2]),4)]
if __name__=='__main__':
 results={}
 for p in sorted((run/'a1-slim/published').glob('*/config.json')):
  c=json.loads(p.read_text());k=p.parent.name;m=c['views'][c['default_view']]['input']
  try:
   points,source=table_points(m);r=rectangle(points);results[k]=dict(source=source,corners=r.tolist())
  except Exception as e:results[k]=dict(error=repr(e));print(k,repr(e),flush=True)
 (root/'tables.json').write_text(json.dumps(results,indent=1))
