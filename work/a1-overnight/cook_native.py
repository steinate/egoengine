"""Recook the recorded objects with the installed Isaac Sim 4.1 convex-cooking implementation."""
import hashlib,json,sys,traceback
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=4']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
import omni.usd
from omni.physx import get_physx_cooking_interface
from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
from pxr import Gf,Usd,UsdUtils,UsdGeom,UsdPhysics,PhysicsSchemaTools,Vt
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def solve(f):
    rows=json.loads(f.read_text());display=rows[0];src=Usd.Stage.Open(display['path']);ctx=omni.usd.get_context();ctx.new_stage();stage=ctx.get_stage();stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdPhysics.Scene.Define(stage,'/World/physics')
    out=root/'native_hulls'/f.stem;out.mkdir(exist_ok=True,parents=True);results={};data={}
    for row in display['physics']:
        name=row['root'].split('/')[-1]
        if not name.startswith('oo3d_object'):continue
        geom=[p for p in row['prims'] if p['physics'].get('physics:approximation')=='convexDecomposition']
        assert len(geom)==1,(name,geom)
        node=src.GetPrimAtPath(geom[0]['prim']);m=UsdGeom.Mesh(node);M=np.asarray(m.ComputeLocalToWorldTransform(0)).T
        xyz=np.asarray(m.GetPointsAttr().Get(0))@M[:3,:3].T+M[:3,3];center=xyz.mean(0);path='/World/'+name
        proxy=UsdGeom.Mesh.Define(stage,path);proxy.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz-center,dtype='f4')))
        proxy.CreateFaceVertexCountsAttr(m.GetFaceVertexCountsAttr().Get(0));proxy.CreateFaceVertexIndicesAttr(m.GetFaceVertexIndicesAttr().Get(0))
        p=proxy.GetPrim();UsdPhysics.RigidBodyAPI.Apply(p);UsdPhysics.CollisionAPI.Apply(p);UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr().Set('convexDecomposition')
        params={}
        for attr in node.GetAttributes():
            nm=attr.GetName()
            if nm.startswith('physxConvexDecompositionCollision:') and attr.HasAuthoredValueOpinion():
                p.CreateAttribute(nm,attr.GetTypeName()).Set(attr.Get(0));params[nm]=str(attr.Get(0))
        from pxr import PhysxSchema
        PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
        got=[]
        def callback(code,hulls):
            if code==PhysxCollisionRepresentationResult.RESULT_VALID:
                for hull in hulls:got.append(np.array([[p.x,p.y,p.z] if hasattr(p,'x') else list(p) for p in hull.vertices],dtype=float)+center)
        get_physx_cooking_interface().request_convex_collision_representation(stage_id=stage_id,collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),run_asynchronously=False,on_result=callback)
        if not got:raise ValueError('No native convexes for '+path)
        total=np.concatenate(got);bounds=np.stack([total.min(0),total.max(0)]);raw=np.stack([xyz.min(0),xyz.max(0)]);err=float(abs(bounds-raw).max());assert err<.010,(err,path)
        for j,hull in enumerate(got):data[f'{name}_{j}']=hull
        results[name]=dict(prim=str(node.GetPath()),pieces=len(got),recorded_bounds_m=raw.tolist(),cooked_bounds_m=bounds.tolist(),max_axis_bound_error_m=err,parameters=params)
    assert len(results)==2;np.savez_compressed(out/'world.npz',**data)
    (out/'receipt.json').write_text(json.dumps(dict(key=f.stem,source=display['path'],source_sha256=sha(display['path']),native_sha256=sha(out/'world.npz'),solver_sha256=sha(__file__),objects=results)))
    print('COOKED',f.stem,[(k,v['pieces'],v['max_axis_bound_error_m']) for k,v in results.items()],flush=True)
for f in sorted((root/'authored_physics').glob('*.json')):
    try:solve(f)
    except Exception:traceback.print_exc()
app.close()
