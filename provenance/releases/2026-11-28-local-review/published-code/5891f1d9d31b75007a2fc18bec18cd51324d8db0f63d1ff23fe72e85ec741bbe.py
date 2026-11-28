"""Re-simulate the upstream particle fluid against the recorded kinematic container motion in Isaac 4.1."""
import os,sys,ast,types,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent;run=here.parent;key=sys.argv[1];sys.argv=[sys.argv[0],'--allow-root']
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
import numpy as np, yaml,omni.usd,carb
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,PhysxSchema,Gf,Sdf,Vt
from scipy.spatial.transform import Rotation as Rot
from omni.physx.scripts import particleUtils
from omni.isaac.core.utils.prims import get_prim_at_path
from omni.isaac.core import SimulationContext
from omni.isaac.core.utils.stage import create_new_stage
import omni.physx
d=here/key;row=json.loads((d/'task.json').read_bytes());src=json.loads((d/row['recorded_view']/'source.json').read_bytes());root=run.parent/'egoengine/workflows/simbox/core'
kind=key.rsplit('_',2)[0];side=key.rsplit('_',2)[1];folder=('water_plant' if kind=='watering_plants' else kind)
episode_configs=list((Path(src['original'])/'config').glob('**/'+folder+'/'+side+'/*.yaml'))
candidates=episode_configs+list((Path(src['original'])/'config/adapters').glob('*.yaml'))+list((root/'configs/tasks/basic'/('lift2' if 'lift2' in src['robot'] else 'split_aloha')/folder/side).glob('*.yaml'))+list((root/'configs/tasks/basic/split_aloha'/folder/side).glob('*.yaml'))
def find_cfg(v):
    if isinstance(v,list):
        for item in v:
            result=find_cfg(item)
            if result:return result
    if isinstance(v,dict):
        if 'fluid' in v and isinstance(v['fluid'],dict):return v['fluid']
        for value in v.values():
            result=find_cfg(value)
            if result:return result
config_path=next(p for p in candidates if find_cfg(yaml.safe_load(p.read_bytes())))
cfg=find_cfg(yaml.safe_load(config_path.read_bytes()));container=cfg['container_name']
orig=Usd.Stage.Open(src['stage']);n=row['frames'];original=Path(src['original'])
if src['layout']:
    layout=Path(src['layout']);fit=json.loads((layout/'fit.json').read_bytes());motion=np.load(layout/'motion.npz')
    pairs=[(path.split('.xformOp:')[0],motion[name],path.split('.xformOp:')[-1]) for name,path in fit['paths'].items() if '/Aligned.' in path]
elif (original/'objects.npz').exists():
    motion=np.load(original/'objects.npz')
    pairs=[(path,motion[name],'transform:episode') for name,path in json.loads((original/'retarget.json').read_bytes())['paths'].items()]
else:
    paths=json.loads((original/'scene-check.json').read_bytes())['object_matrix_max_abs'];pairs=[(p,None,None) for p in paths if '/Aligned' in p]
def triangles(prim):
    own=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T;out=[]
    for child in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
        if not child.IsA(UsdGeom.Mesh) or 'collis' in str(child.GetPath()).lower():continue
        m=UsdGeom.Mesh(child)
        if m.ComputeVisibility(0)=='invisible' or m.ComputePurpose() in ('proxy','guide'):continue
        v=np.asarray(m.GetPointsAttr().Get(0));idx=np.asarray(m.GetFaceVertexIndicesAttr().Get());cnt=np.asarray(m.GetFaceVertexCountsAttr().Get())
        if not len(cnt):continue
        q=np.linalg.inv(own)@np.asarray(m.ComputeLocalToWorldTransform(0)).T;v=v@q[:3,:3].T+q[:3,3];h=np.cumsum(np.r_[0,cnt[:-1]])
        for j in range(1,int(cnt.max())-1):
            u=h[cnt>j+1];out.append(v[idx[np.stack([u,u+j,u+j+1],1)]])
    return np.concatenate(out)
meshes={};colliders={}
def source_collider(prim):
    for item in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
        if not item.IsA(UsdGeom.Mesh):continue
        for spec in item.GetPrimStack():
            path=spec.layer.realPath
            if not path or not path.endswith(('.usd','.usda','.usdc')):continue
            source=Usd.Stage.Open(path,load=Usd.Stage.LoadNone);q=source.GetPrimAtPath(spec.path)
            if not q or not q.HasAPI(UsdPhysics.CollisionAPI):continue
            attrs={a.GetName():a.Get() for a in q.GetAttributes() if a.GetName().startswith(('physics:','physx')) and a.HasAuthoredValueOpinion()}
            return q.GetAppliedSchemas(),attrs,str(path),str(spec.path)
    return [],{},None,None
for path,track,attr in pairs:
    prim=orig.GetPrimAtPath(path);xf=UsdGeom.Xformable(prim);tri=triangles(prim);name=path.split('/')[2]
    if track is None:T=np.stack([np.array(xf.ComputeLocalToWorldTransform(f)).T for f in range(n)])
    else:
        before=np.array(UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(0)).T;after=np.eye(4);seen=False
        for op in xf.GetOrderedXformOps():
            if str(op.GetOpName())=='xformOp:'+attr:seen=True;continue
            if seen:after=after@np.array(op.GetOpTransform(0)).T
            else:before=before@np.array(op.GetOpTransform(0)).T
        assert seen;T=before@track@after
    scale=T[0,:3,:3];tri=tri@scale.T;T[:,:3,:3]=T[:,:3,:3]@np.linalg.inv(scale)
    meshes[name]=(tri,T);colliders[name]=source_collider(prim)
assert container in meshes and len(meshes)>=2,(container,list(meshes))
create_new_stage();stage=omni.usd.get_context().get_stage();UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
settings=carb.settings.get_settings()
for k in ('/physics/updateToUsd','/physics/updateParticlesToUsd','/physics/updateVelocitiesToUsd'):settings.set_bool(k,True)
sim=SimulationContext(physics_dt=1/120,rendering_dt=1/30,stage_units_in_meters=1,backend='numpy',device='cpu',set_defaults=True)
pc=sim.get_physics_context();pc.enable_gpu_dynamics(True);pc.set_broadphase_type('GPU');pc.enable_fabric(False)
actors={}
for name,(tri,T) in meshes.items():
    root_x=UsdGeom.Xform.Define(stage,'/World/Body_'+name);op=root_x.AddTransformOp();op.Set(Gf.Matrix4d(T[0].T.tolist()))
    prim=root_x.GetPrim();rigid=UsdPhysics.RigidBodyAPI.Apply(prim);rigid.CreateKinematicEnabledAttr(True)
    v,i=np.unique(np.round(tri.reshape(-1,3),8),axis=0,return_inverse=True);mesh=UsdGeom.Mesh.Define(stage,root_x.GetPath().AppendChild('shell'));mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype('f')));mesh.CreateFaceVertexIndicesAttr(i.tolist());mesh.CreateFaceVertexCountsAttr([3]*len(tri));mesh.CreateSubdivisionSchemeAttr('none')
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
    schemas,attrs,asset,node=colliders[name]
    for schema in schemas:
        if schema.startswith(('Physics','Physx')):mesh.GetPrim().AddAppliedSchema(schema)
    for attr,value in attrs.items():
        dest=mesh.GetPrim().GetAttribute(attr)
        if dest:dest.Set(value)
    mesh.CreateDoubleSidedAttr(True)
    print('COLLIDER',name,asset,node,attrs,flush=True)
    actors[name]=(op,T)
module=ast.parse((root/'tasks/banana.py').read_bytes());methods={fn.name:fn for c in module.body if isinstance(c,ast.ClassDef) for fn in c.body if isinstance(fn,ast.FunctionDef) and fn.name in ('_set_fluid','_create_colored_material')}
environment=dict(globals());exec(compile(ast.Module(list(methods.values()),type_ignores=[]),str(root/'tasks/banana.py'),'exec'),environment)
obj=types.SimpleNamespace(stage=stage,cfg={'fluid':cfg},first_set_fluid=True,_defaultFluidPath=Sdf.Path('/World/Fluid'))
obj._get_container_center=lambda:meshes[container][1][0,:3,3];obj._create_colored_material=types.MethodType(environment['_create_colored_material'],obj)
particles=environment['_set_fluid'](obj)
# Geometry is reconstructed from the particle positions after simulation; the simulation does not need live meshing.
api=PhysxSchema.PhysxParticleIsosurfaceAPI(obj.particle_system.GetPrim());api.CreateIsosurfaceEnabledAttr(False)
app.update();app.update();sim.initialize_physics();sim.play();pc.enable_fabric(False);settings.set_bool('/physics/suppressReadback',False);iface=omni.physx.get_physx_interface()
def positions():
    iface.update_transformations(False,True,True,False)
    state=PhysxSchema.PhysxParticleSetAPI(particles.GetPrim()).GetSimulationPointsAttr().Get()
    return np.asarray(state if state is not None and len(state) else particles.GetPointsAttr().Get(),dtype=np.float32).copy()
initial=positions()
timeline=omni.timeline.get_timeline_interface()
if not timeline.is_playing():timeline.play()
for j in range(260):
    sim.step(render=True)
    if j in (1,30):print('WARM',j,sim.is_playing(),sim.current_time,pc.get_physics_dt(),float(np.max(abs(positions()-initial))),float(np.asarray(particles.GetPointsAttr().Get())[:,2].max()),flush=True)
seated=positions();tri,T=meshes[container];bbox=tri.reshape(-1,3);lo=bbox.min(0)-.008;hi=bbox.max(0)+.008
at=(seated-T[0,:3,3])@T[0,:3,:3];keep=np.isfinite(at).all(1)&(at>=lo).all(1)&(at<=hi).all(1)
if keep.sum()<25 or not np.isfinite(seated).all() or np.max(abs(seated-initial))<.002:raise ValueError(('no retained dynamic fluid',len(initial),int(keep.sum()),seated.min(0),seated.max(0)))
# Use the full upstream solver population; store only fluid retained in the source vessel at frame zero.
frames=[];progress=[]
for f in range(n):
    if f:
        for tick in range(1,5):
            w=tick/4
            for name,(op,T) in actors.items():
                a,b=T[f-1],T[f];q=np.eye(4);q[:3,3]=(1-w)*a[:3,3]+w*b[:3,3];q[:3,:3]=a[:3,:3]@Rot.from_rotvec(w*Rot.from_matrix(a[:3,:3].T@b[:3,:3]).as_rotvec()).as_matrix();op.Set(Gf.Matrix4d(q.T.tolist()))
            sim.step(render=False)
        iface.update_transformations(False,True,True,False)
        if f%2==0:sim.render()
    v=positions()[keep];frames.append(v)
    if f%120==0:print('FRAME',key,f,int(keep.sum()),flush=True)
arr=np.stack(frames);assert np.isfinite(arr).all()
source_T=actors[container][1];l=(arr-source_T[:,None,:3,3])@source_T[:,:3,:3]
exit_count=((l<lo).any(2)|(l>hi).any(2)).sum(1)
if max(exit_count)<5:raise ValueError('fluid never leaves the source vessel')
out=d/os.environ.get('A1_LIQUID_DIR','liquid');out.mkdir(exist_ok=True);np.savez_compressed(out/'track.npz',points=arr.astype(np.float32))
(out/'receipt.json').write_text(json.dumps(dict(method='upstream PhysX replay',cfg=cfg,yaml_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),upstream_sha256=hashlib.sha256((root/'tasks/banana.py').read_bytes()).hexdigest(),frames=n,retained=int(keep.sum()),initial_count=len(initial),exit_peak=int(max(exit_count)),container=container,colliders={k:dict(asset=v[2],prim=v[3],approximation=v[1].get('physics:approximation','none')) for k,v in colliders.items()})))
print('FINISH',key,flush=True);app.close()
