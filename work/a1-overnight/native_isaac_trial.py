"""Independent, unpowered native PhysX replication of whole pickup and of the transport-only control."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
args=sys.argv[1:];sys.argv=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=4']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
from omni.isaac.core import World
import omni.physics.tensors as tensors
from pxr import Gf,Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation,Slerp
base=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def xf(stage,path,xyz,quat):
    x=UsdGeom.Xform.Define(stage,path);x.AddTranslateOp().Set(Gf.Vec3d(*map(float,xyz)));x.AddOrientOp().Set(Gf.Quatf(float(quat[3]),Gf.Vec3f(*map(float,quat[:3]))));return x.GetPrim()
def tri_mesh(stage,path,verts,material):
    hull=ConvexHull(verts);face=hull.simplices.copy()
    tri=verts[face];reverse=np.sum(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*hull.equations[:,:3],axis=1)<0
    face[reverse]=face[reverse][:,[0,2,1]]
    mesh=UsdGeom.Mesh.Define(stage,path);mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts,dtype='f4')));mesh.CreateFaceVertexIndicesAttr(face.ravel().tolist());mesh.CreateFaceVertexCountsAttr([3]*len(face));prim=mesh.GetPrim();UsdPhysics.CollisionAPI.Apply(prim);UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull');coll=PhysxSchema.PhysxCollisionAPI.Apply(prim);coll.CreateContactOffsetAttr(.0010);coll.CreateRestOffsetAttr(0.0);UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics')
def main(k,v):
    probe=base/'passive'/v/k/'probe.npz';meta=json.loads(probe.with_name('meta.json').read_text());orig=dict(np.load(probe));stamp=json.loads((base/'native_hulls'/k/'receipt.json').read_text());p=base/'native_hulls'/k/'world.npz';assert stamp['native_sha256']==digest(p);hulls=dict(np.load(p));wit=json.loads((base/'table_witness'/(k+'.json')).read_text());item,fixture=wit['object'],wit['fixture'];a,b=orig['b'].item(),orig['e'].item();T=orig['T'];massrow=json.loads((base/'authored_physics'/(k+'.json')).read_text())[0]['physics'];mass=next(float(p['physics']['physics:mass']) for case in massrow if case['root']=='/World/'+item for p in case['prims'] if 'physics:mass' in p['physics'])
    dt=1/240;world=World(physics_dt=dt,rendering_dt=1/30,stage_units_in_meters=1,backend='numpy',device='cpu');stage=world.stage
    mat=UsdShade.Material.Define(stage,'/World/SkinSurface');m=UsdPhysics.MaterialAPI.Apply(mat.GetPrim());m.CreateStaticFrictionAttr(.65);m.CreateDynamicFrictionAttr(.65);m.CreateRestitutionAttr(0.)
    crop=json.loads((base/'front_band'/(k+'.json')).read_text()) if (base/'front_band'/(k+'.json')).exists() else None
    cases=[('full',0,len(T),False,'scene'),('full_without_hand',0,len(T),True,'scene'),('transport',a,b,False,None),('transport_without_hand',a,b,True,None),('fixture_plane',0,len(T),False,'fixture')]
    if crop:cases.extend([('source_front',0,len(T),False,'rgb'),('source_front_without_hand',0,len(T),True,'rgb')])
    names=sorted(key[8:] for key in orig if key.startswith('after_g_'));views=[];obj=[];tracks=[];motion=[];info=[]
    for i,(title,start,end,empty,table) in enumerate(cases):
        root='/World/Trial'+str(i);offset=np.array([i*6.,0.,0.]);q=Rotation.from_matrix(T[start,:3,:3]).as_quat();o=xf(stage,root+'/Item',T[start,:3,3]+offset,q);UsdPhysics.RigidBodyAPI.Apply(o);UsdPhysics.MassAPI.Apply(o).CreateMassAttr(mass)
        for j,h in enumerate([v for key,v in hulls.items() if key.startswith(item+'_')]):tri_mesh(stage,root+'/Item/h'+str(j),(h-T[0,:3,3])@T[0,:3,:3],mat)
        if table:
            for j,h in enumerate([v for key,v in hulls.items() if key.startswith(fixture+'_')]):tri_mesh(stage,root+'/Fixture/h'+str(j),h+offset,mat)
            c=orig['table_corners'].copy()
            if table=='fixture':c[:,2]=wit['witness_height']
            if table=='rgb':
                height,y0,slope=crop['height_front_y_slope'];front=c[:,1]<c[:,1].mean();c[front,1]=y0+slope*c[front,0];c[:,2]=height
            tri_mesh(stage,root+'/Table',np.concatenate([c,c-[0,0,.04]])+offset,mat)
        models=[]
        if not empty:
            for j,n in enumerate(names):
                pos=orig['after_pos_'+n];rot=orig['after_rot_'+n];path=root+'/Finger'+str(j);r=xf(stage,path,pos[start]+offset,Rotation.from_matrix(rot[start]).as_quat());UsdPhysics.RigidBodyAPI.Apply(r).CreateKinematicEnabledAttr(True);tri_mesh(stage,path+'/Skin',orig['after_g_'+n],mat);models.append(path)
        frames=np.arange(start,end);grid=np.arange((end-start-1)*8+1)/8+start
        rt=np.stack([np.c_[np.stack([np.interp(grid,frames,col) for col in orig['after_pos_'+n][start:end].T],1)+offset,Slerp(frames,Rotation.from_matrix(orig['after_rot_'+n][start:end]))(grid).as_quat()] for n in names],axis=1) if models else []
        motion.append(rt);views.append(models);obj.append(root+'/Item');tracks.append([]);info.append(dict(title=title,start=int(start),end=int(end),offset=offset))
    world.reset();sim=tensors.create_simulation_view('numpy');sim.set_subspace_roots('/');single=np.array([0],dtype='uint32')
    objects=[sim.create_rigid_body_view(n) for n in obj];hands=[[sim.create_rigid_body_view(n) for n in row] for row in views]
    bodies=[]
    for i,(o,d) in enumerate(zip(objects,info)):
        f=d['start'];pose=np.r_[T[f,:3,3]+d['offset'],Rotation.from_matrix(T[f,:3,:3]).as_quat()];o.set_transforms(pose[None],single);vel=np.zeros(6)
        if f:
            vel[:3]=(T[f+1,:3,3]-T[f,:3,3])*30;vel[3:]=Rotation.from_matrix(T[f+1,:3,:3]@T[f,:3,:3].T).as_rotvec()*30
        o.set_velocities(vel[None],single);bodies.append(dict(mass_kg=o.get_masses().tolist(),center_of_mass=o.get_coms().tolist(),inertia=o.get_inertias().tolist()))
    for step in range((len(T)-1)*8+1):
        for i,(o,d) in enumerate(zip(objects,info)):
            stop=(d['end']-d['start']-1)*8
            if step>stop:continue
            if step%8==0:tracks[i].append(o.get_transforms()[0].copy())
            if step<stop:
                for j,g in enumerate(hands[i]):g.set_kinematic_targets(motion[i][step+1,j][None],single)
        if step%800==0:print('native substep',step,flush=True)
        if step<(len(T)-1)*8:world.step(render=False)
    out=base/'isaac_free'/v/k;out.mkdir(exist_ok=True,parents=True);arrays={};report=[]
    for i,d in enumerate(info):
        y=np.asarray(tracks[i]);y[:,:3]-=d['offset'];start,end=d['start'],d['end'];ref=T[start:end];err=np.linalg.norm(y[:,:3]-ref[:,:3,3],axis=1)*1000;ang=(Rotation.from_quat(y[:,3:]).inv()*Rotation.from_matrix(ref[:,:3,:3])).magnitude()*180/np.pi
        sl=slice(a-start,b-start);title=d['title'];arrays[title]=y;report.append(dict(case=title,frame_count=len(y),carry_mm=float(err[sl].max()),carry_deg=float(ang[sl].max()),at_contact_xyz_mm=((y[a-start,:3]-T[a,:3,3])*1000).tolist(),end_position_error_mm=float(err[-1]),end_rotation_error_deg=float(ang[-1]),body=bodies[i]))
    np.savez_compressed(out/'motion.npz',**arrays);(out/'result.json').write_text(json.dumps(dict(worker=meta['worker_sha256'],inputs={p.name:digest(p) for p in [p,probe,Path(__file__)]},mass_kg=mass,engine='Isaac Sim 4.1 CPU PhysX; kinematic finger convexes; item free after initialization; restitution 0 friction 0.65; 240 Hz; no hand-force limit',tests=report,motion_sha256=digest(out/'motion.npz'))));print('done',[(r['case'],round(r['carry_mm'],2)) for r in report],flush=True)
try:main(*args)
finally:app.close()
