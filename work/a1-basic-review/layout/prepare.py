"""Fit an upright Worker and a table-normal binocular camera to a verified source replay."""
from pathlib import Path
import hashlib, json, sys, io
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf
import lmdb

base=Path(__file__).resolve().parent
run=base.parent
basic=run/'a1-basic-review'
sys.path[:0]=[str(run/'human41'),str(run/'task-pairs')]
from human_control import Human
from camera_frame import pose_head
exec((run/'a1-contact-expansion/extract_pair.py').read_text().split('import argparse')[0])
tasks=json.loads((base/'tasks.json').read_text())
h=Human()
def read(p):return json.loads(p.read_text())
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def frame(x,z):
    x=norm(x-z*np.sum(x*z,axis=-1,keepdims=True))
    return np.stack([x,np.cross(z,x),z],axis=-1)
def fk(local,w):
    out=local.copy()
    for j,p in enumerate(h.parents):out[:,j]=(w if p<0 else out[:,p])@local[:,j]
    return out
def matrix(x):return np.asarray(x).T
def tabletop(stage,path,t):
    prim=stage.GetPrimAtPath(path)
    allpts=[]
    for p in Usd.PrimRange(prim):
        if not p.IsA(UsdGeom.Mesh) or 'collis' in str(p.GetPath()).lower():continue
        m=UsdGeom.Mesh(p);v=m.GetPointsAttr().Get(t)
        if v is None:continue
        a=matrix(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(t))
        allpts.append(np.array(v)@a[:3,:3].T+a[:3,3])
    pts=np.concatenate(allpts);z=np.max(pts[:,2])
    v=pts[pts[:,2]>z-.035,:2]
    pol=v[ConvexHull(v).vertices]
    edges=norm(np.roll(pol,-1,axis=0)-pol)
    dirs=np.stack([edges,np.stack([-edges[:,1],edges[:,0]],axis=-1)],axis=-1)
    uv=pol@dirs;idx=np.argmin(np.prod(np.ptp(uv,axis=1),axis=-1));q=dirs[idx]
    limits=np.array([uv[idx].min(0),uv[idx].max(0)])
    corners=np.array([[a,b] for a in limits[:,0] for b in limits[:,1]])@q.T
    return np.c_[corners,np.ones(4)*z],np.c_[q.T,np.zeros(2)]
def find_worker(r):
    if 'tag' not in r:return basic/r['key']/'worker.npz'
    # Locate the exact animation that was actually reviewed, including the cup refinement.
    for root in [run/'a1-hoi-refinement/three-task',run/'a1-coverage',run/'a1-worker-five',run/'a1-coverage-optics',run/'a1-coverage-reach',run/'a1-coverage-viewfit',run/'a1-coverage-stance',run/'a1-worker-contact',run/'a1-contact-expansion']:
        for p in root.glob(r['tag']+'*/worker.npz'):
            if hashlib.sha256(p.read_bytes()).hexdigest()==r['worker_hash']:return p
    raise FileNotFoundError(r['key']+' '+r['worker_hash'])
def source(r,out):
    key=r['key'];kind='legacy' if 'tag' in r else 'cloth' if key.startswith('fold_') else 'rigid'
    if kind=='legacy':
        src=run/'a1-five-replays'/r['tag']/'replay.usdc';table='/World/table'
    else:
        data=read(basic/key/'retarget.json');src=Path(data['asset']);table='/root/model/shapes/shape_27/instance_0' if kind=='cloth' else data['paths']['00000000000000000000000000000000']
    orig=Usd.Stage.Open(str(src))
    if not orig.GetPrimAtPath(table) and orig.GetPrimAtPath('/World/conveyor'):
        belt='/World/conveyor/World/track_01'
        table=belt if orig.GetPrimAtPath(belt) else '/World/conveyor'
    corners,axes=tabletop(orig,table,1 if kind=='cloth' else 0)
    layer=out/'scene.usda'
    if layer.exists():layer.unlink()
    st=Usd.Stage.CreateNew(str(layer));world=UsdGeom.Xform.Define(st,'/World');st.SetDefaultPrim(world.GetPrim());UsdGeom.SetStageUpAxis(st,'Z');UsdGeom.SetStageMetersPerUnit(st,1.)
    motion={};paths={}
    if kind!='cloth':
        world.GetPrim().GetReferences().AddReference(str(src),'/World')
    if kind=='legacy':
        for p in orig.Traverse():
            for a in p.GetAttributes():
                if a.GetName()=='xformOp:transform:a1Replay' and a.GetNumTimeSamples():
                    paths[str(a.GetPath())]=str(a.GetPath());motion[str(a.GetPath())]=np.array([matrix(a.Get(i)) for i in range(r['frames'])])
    if kind=='rigid':
        for k,m in np.load(basic/key/'objects.npz').items():
            path=data['paths'][k]+'.xformOp:transform:episode';paths[k]=path;motion[k]=m
        raw=read(basic/'matched_rigid'/key/'source.json')
        with lmdb.open(str(Path(raw['raw'])/'lmdb'),readonly=True,lock=False) as env,env.begin() as tx:
            links=Safe(io.BytesIO(tx.get(b'observation/robot/joint_world_pose'))).load()
        rob=st.DefinePrim('/World/Robot','Xform');rob.GetReferences().AddReference('/sim-oss/myData-A1/sim/official_sim_assets/lift2/robot_invisible.usd')
        for k in links[0]:
            dest='/World/Robot/'+k.split('/lift2/',1)[1];p=st.GetPrimAtPath(dest)
            if not p:continue
            if not any('/'+s+'/' in dest for s in ('fl','fr')):continue
            xf=UsdGeom.Xformable(p);xf.ClearXformOpOrder();op=xf.AddTransformOp(opSuffix='record');xf.SetResetXformStack(True)
            m=np.tile(np.eye(4),(len(links),1,1));m[:,:3,3]=[v[k][0] for v in links]
            q=np.array([v[k][1] for v in links]);m[:,:3,:3]=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
            # World transforms are stored as locals under an identity arm container, without reset stacks.
            xf.SetResetXformStack(False)
            parent=matrix(UsdGeom.Xformable(p.GetParent()).ComputeLocalToWorldTransform(0))
            motion[dest]=np.linalg.inv(parent)@m;paths[dest]=str(op.GetAttr().GetPath());op.Set(Gf.Matrix4d(motion[dest][0].T.tolist()))
        assert sum('/link' in k for k in paths)>=16,key
        # Only the two recorded arm chains are needed in the eye view.
        for p in st.GetPrimAtPath('/World/Robot/lift2/lift2').GetChildren():
            if p.GetName() not in ('fl','fr'):p.SetActive(False)
    if kind=='cloth':
        rob=UsdGeom.Xform.Define(st,'/World/Robot')
        for p in orig.GetPrimAtPath('/root/model/shapes').GetChildren():
            idx=int(p.GetName().split('_')[-1])
            for child in p.GetChildren():
                m=UsdGeom.Mesh(child)
                if not m or m.ComputeVisibility(r['frames']//2)=='invisible' or idx in (26,28):continue
                dst='/World/Table' if idx==27 else '/World/Robot/'+p.GetName()+'/'+child.GetName()
                mesh=UsdGeom.Mesh.Define(st,dst)
                for an in ['points','faceVertexCounts','faceVertexIndices','normals']:
                    a=m.GetPrim().GetAttribute(an);v=a.Get(1)
                    if v is not None:mesh.GetPrim().GetAttribute(an).Set(v)
                mesh.CreateDisplayColorAttr([(.028,.026,.025) if idx==27 else (.10,.12,.14)])
                op=mesh.AddTransformOp();motion[dst]=np.array([matrix(m.ComputeLocalToWorldTransform(i+1)) for i in range(r['frames'])]);paths[dst]=str(op.GetAttr().GetPath());op.Set(Gf.Matrix4d(motion[dst][0].T.tolist()))
        m=UsdGeom.Mesh(orig.GetPrimAtPath('/root/model/triangles'));cloth=UsdGeom.Mesh.Define(st,'/World/Cloth')
        for a in ['points','faceVertexCounts','faceVertexIndices']:cloth.GetPrim().GetAttribute(a).Set(m.GetPrim().GetAttribute(a).Get(1))
        cloth.CreateDoubleSidedAttr(True);cloth.CreateDisplayColorAttr([{'fold_short_pants':(.064,.087,.018),'fold_towels':(.13,.008,.007),'fold_short_shirts':(.009,.017,.019)}[key]])
        fabric_material=UsdShade.Material.Define(st,'/World/FabricMaterial')
        shader=UsdShade.Shader.Define(st,'/World/FabricMaterial/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(cloth.GetDisplayColorAttr().Get()[0])
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.96)
        shader.CreateInput('specularColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.012))
        fabric_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(cloth.GetPrim()).Bind(fabric_material)
    for p in list(st.Traverse()):
        if p.GetTypeName().startswith('Physics'):p.SetActive(False);continue
        a=p.GetMetadata('apiSchemas')
        if a:
            vals=a.ApplyOperations([])
            if any(k.startswith(('Physics','Physx')) for k in vals):
                p.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([k for k in vals if not k.startswith(('Physics','Physx'))]))
    st.GetRootLayer().Save();np.savez_compressed(out/'motion.npz',**motion)
    return kind,str(src),corners,axes,paths
def fit(r):
    out=base/r['key'];out.mkdir(exist_ok=True);wfile=find_worker(r)
    kind,src,corners,axes,paths=source(r,out)
    d=np.load(wfile);local=d['local'].astype(float);n=len(local);w=d['world_transform'];g=fk(local,w)
    ix=h.idx;should=[ix('L_Upperarm'),ix('R_Upperarm')];oldr=norm((g[0,should[1],:3,3]-g[0,should[0],:3,3])*[1,1,0]);z=np.array([0.,0.,1.])
    right=max([*axes,*-axes],key=lambda x:np.dot(x,oldr));forward=np.cross(z,right)
    pose=pose_head(h,h.rest,32);rest=fk(pose[None],np.eye(4))[0]
    pelvis=ix('Hip');neck=ix('NeckTwist01')
    restbasis=frame(rest[should[1],:3,3]-rest[should[0],:3,3],norm(rest[neck,:3,3]-rest[pelvis,:3,3]))
    W=np.eye(4);W[:3,:3]=frame(right,z)@restbasis.T
    nextlocal=np.tile(pose,(n,1,1,1))
    for s in ('L','R'):
        descendants=[j for j,name in enumerate(h.names) if '/'+s+'_Clavicle' in name]
        nextlocal[:,descendants]=local[:,descendants]
    g0=fk(nextlocal,W)
    wrists=[ix(s+'_Hand') for s in ('L','R')];elbows=[ix(s+'_Forearm') for s in ('L','R')]
    orig=g[:,:, :3,3];zero=g0[:,:,:3,3];shift0=np.median(orig[:,should]-zero[:,should],axis=(0,1))
    cap=np.linalg.norm(zero[:,elbows]-zero[:,should],axis=-1)+np.linalg.norm(zero[:,wrists]-zero[:,elbows],axis=-1)
    if r['key']=='pick_the_priced_item':
        shift0+=np.array([.06,-.21,.02])  # clear the recorded left robot forearm at release
    def loss(sh):
        e=np.maximum(np.linalg.norm(orig[:,wrists]-zero[:,should]-sh,axis=-1)-cap+.0003,0)
        return 4000*e.max()**2+100*np.mean(e**2)+np.sum((sh-shift0)**2)
    W[:3,3]=minimize(loss,shift0,method='Powell').x
    errors=[]
    for s in ('L','R'):
        a,b,c=[ix(s+'_'+j) for j in ('Upperarm','Forearm','Hand')]
        f=fk(nextlocal,W);P,E,H=f[:,:,:3,3][:,[a,b,c]].transpose(1,0,2);goal=orig[:,c]
        l1=np.linalg.norm(E-P,axis=1);l2=np.linalg.norm(H-E,axis=1)
        v=norm(goal-P);dist=np.clip(np.linalg.norm(goal-P,axis=1),abs(l1-l2)+1e-6,l1+l2-1e-6)
        x=(l1*l1-l2*l2+dist*dist)/(2*dist);pole=orig[:,b]-P;pole=norm(pole-v*np.sum(v*pole,axis=1)[:,None])
        elbow=P+v*x[:,None]+pole*np.sqrt(np.maximum(0,l1*l1-x*x))[:,None];hand=P+v*dist[:,None]
        def basis(v1,v2):
            normal=norm(np.cross(v1,v2));return frame(v1,normal)
        for j,destdir,olddir in [(a,elbow-P,E-P),(b,hand-elbow,H-E)]:
            old=basis(olddir,np.cross(np.cross(E-P,H-E),olddir));new=basis(destdir,np.cross(np.cross(elbow-P,hand-elbow),destdir))
            target=new@old.transpose(0,2,1)@f[:,j,:3,:3]
            parent=f[:,h.parents[j],:3,:3] if j==a else upper
            nextlocal[:,j,:3,:3]=parent.transpose(0,2,1)@target
            if j==a:upper=target
            else:lower=target
        nextlocal[:,c,:3,:3]=lower.transpose(0,2,1)@g[:,c,:3,:3]
        actual=fk(nextlocal,W)[:,c,:3,3];errors.append(float(np.max(np.linalg.norm(actual-goal,axis=1))))
    g1=fk(nextlocal,W);eye=g1[0,:,:,3][[ix('L_Eye'),ix('R_Eye')],:3].mean(0)
    # Fit a constant pitch and lens from all recorded wrist trajectories and the actual work surface.
    contacts=read(wfile.parent/'retarget.json')['contacts']
    if isinstance(contacts,dict):
        contacts=[dict(c,side=side) for side,items in contacts.items() for c in items]
    sample=[]
    for c in contacts:
        side=c['side'];lo=c.get('begin',c.get('start',0));hi=c.get('end',c.get('end_exclusive',n))
        sample.append(g1[lo:hi:2,ix(side+'_Hand'),:3,3])
        sample.append(g1[lo:hi:2,ix(side+'_Index3'),:3,3])
    landmarks=np.concatenate(sample)
    pitch_grid=np.deg2rad(np.arange(22,74,1))
    def optics(pitch,origin):
        optical=forward*np.cos(pitch)-z*np.sin(pitch)
        R=np.stack([right,np.cross(right,optical),-optical],axis=1)
        view=(landmarks-origin)@R
        ratio=np.abs(view[:,:2])/np.maximum(.015,-view[:,2,None])
        return min(np.array([16.,8.3])/np.maximum(.02,ratio.max(0))),R
    pitch=max(pitch_grid,key=lambda angle:optics(angle,eye)[0])
    _,R=optics(pitch,eye)
    old_optical=W[:3,:3]@h.world[:3,:3].T@np.array([0,np.cos(np.deg2rad(32)),-np.sin(np.deg2rad(32))])
    turn=Rotation.align_vectors([-R[:,2]],[old_optical])[0].as_matrix()
    head_parent=g1[:,h.parents[neck],:3,:3]
    nextlocal[:,neck,:3,:3]=head_parent.transpose(0,2,1)@turn@g1[:,neck,:3,:3]
    g1=fk(nextlocal,W);eye=g1[0,:,:,3][[ix('L_Eye'),ix('R_Eye')],:3].mean(0)
    fit_lens,R=optics(pitch,eye);lens=float(np.clip(fit_lens,6.,19.))
    cam=np.eye(4);cam[:3,:3]=R;cam[:3,3]=eye
    q=norm(g1[:,neck,:3,3]-g1[:,pelvis,:3,3]);tilt=float(np.rad2deg(np.arccos(np.clip(q@z,-1,1))).max())
    before_yaw=float(np.rad2deg(np.arccos(np.clip(norm(d['ego'][:3,0]*[1,1,0])@right,-1,1))))
    assert tilt<.02 and max(errors)<.035,(r['key'],tilt,errors)
    # Bone translations stay native; store float32 animation only after solving in world space.
    np.savez_compressed(out/'worker.npz',local=nextlocal.astype('f4'),world_transform=W,ego=cam,time=d['time'],source_frame=d['source_frame'])
    audit=dict(key=r['key'],kind=kind,source=src,source_worker=str(wfile),frames=n,paths=paths,ego_focal_mm=lens,camera=cam.tolist(),table_corners=corners.tolist(),right=right.tolist(),old_camera_to_table_deg=before_yaw,roll_deg=0.,torso_tilt_deg=tilt,eye_offset_m=0.,max_wrist_change_m=errors)
    (out/'fit.json').write_text(json.dumps(audit));print('FIT',r['key'],round(before_yaw,1),np.round(errors,4),flush=True)
if __name__=='__main__':
    for r in tasks:
        if not sys.argv[1:] or r['key'] in sys.argv[1:]:
            try:fit(r)
            except Exception:
                import traceback;traceback.print_exc()
