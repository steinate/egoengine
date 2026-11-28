"""Export world-space triangles of the rendered table for exact collision review."""
import json, hashlib, sys
from pathlib import Path
import numpy as np


def export_table(stage_path,output):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.Open(stage_path)
    candidates=[p for p in stage.Traverse() if p.GetName().lower()=='table']
    if not candidates:
        # Some recorded room assets name the stationary desk's components,
        # rather than giving its root the name "table". Select only that
        # explicit table group, never a movable tray/turntable by substring.
        candidates=[p for p in stage.Traverse() if p.GetName().lower().startswith('group_table_')]
    if not candidates:
        candidates=[p for p in stage.Traverse() if p.GetName().lower()=='conveyor']
    roots=[p for p in candidates if not any(p.GetPath()!=q.GetPath() and p.GetPath().HasPrefix(q.GetPath()) for q in candidates)]
    if not roots:
        raise ValueError('Rendered table prim absent; roots '+str([str(p.GetPath()) for p in stage.Traverse() if len(str(p.GetPath()).split('/'))<=4][:40]))
    cache=UsdGeom.XformCache();triangles=[];receipts=[]
    for prim in (p for root in roots for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies())):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):continue
        if UsdGeom.Imageable(prim).ComputeVisibility()==UsdGeom.Tokens.invisible:continue
        if prim.IsA(UsdGeom.Cube):
            size=float(UsdGeom.Cube(prim).GetSizeAttr().Get())
            points=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],dtype=float)*size/2
            faces=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
            counts=np.full(6,4);ids=np.array(faces).ravel()
        else:
            mesh=UsdGeom.Mesh(prim)
            points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
            counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get());ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        M=np.array(cache.GetLocalToWorldTransform(prim)).T
        points=points@M[:3,:3].T+M[:3,3]
        off=0;part=[]
        for n in counts:
            face=ids[off:off+n];off+=n
            for i in range(1,int(n)-1):part.append(points[face[[0,i,i+1]]])
        part=np.asarray(part);triangles.extend(part)
        receipts.append(dict(prim=str(prim.GetPath()),triangles=len(part),min=points.min(0).tolist(),max=points.max(0).tolist()))
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    if not triangles:raise ValueError('Table roots contain no visible supported surface geometry')
    array=np.asarray(triangles,dtype='float32')
    np.savez_compressed(out,triangles=array)
    report=dict(stage=stage_path,stage_sha256=hashlib.sha256(Path(stage_path).read_bytes()).hexdigest(),support_roots=[str(p.GetPath()) for p in roots],prims=receipts,geometry_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),triangles_sha256=hashlib.sha256(array.tobytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(out,len(triangles),flush=True)
    return report


def main(stage_path, output):
    sys.argv=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=4']
    from omni.isaac.kit import SimulationApp
    app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','multi_gpu':False})
    try:export_table(stage_path,output)
    finally:app.close()


if __name__=='__main__':main(*sys.argv[1:])
