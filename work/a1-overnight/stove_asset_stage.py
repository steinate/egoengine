"""Register the two matching gas stoves inside their original animated roots and preserve each hinge sample."""
from stove_heldout import *
from pxr import Gf,UsdGeom,Usd,UsdPhysics
from mechanism import mo
from scipy.spatial.transform import Rotation
from hashlib import sha256
def write(p,mats):
    x=UsdGeom.Xformable(p);x.ClearXformOpOrder();op=x.AddTransformOp(UsdGeom.XformOp.PrecisionDouble,'measuredPair');op.Set(Gf.Matrix4d(mats[0].T.tolist()))
    for i,m in enumerate(mats):op.Set(Gf.Matrix4d(m.T.tolist()),i)
def sample(p,n):
    x=UsdGeom.Xformable(p);return np.stack([np.asarray(x.ComputeLocalToWorldTransform(i)).T for i in range(n)])
def stage(k):
    ss=marks[k][0];bs=HERE/'stove_heldout/profiles';fits=[json.loads((bs/(s+'.json')).read_text())[0] for s in ['left','right']]
    assert [t['name'] for t in fits]==['hearth_0011-rotate','hearth_0050-rotate']
    meshes=[loadcache(D/'meshes'/('hearth_'+s)/(f['name']+'.npz')) for s,f in zip(('left','right'),fits)]
    assert np.array_equal(meshes[0]['v'],meshes[1]['v'])
    nside=int(ss=='right');m=meshes[nside];fit=fits[nside];reg=np.mean([t['registration'] for t in fits],axis=0);fac,dx,dy,dz,yaw=reg
    A=np.eye(4);A[:3,:3]=Rotation.from_rotvec([0,0,yaw]).as_matrix();A[:3,3]=[dx,dy,dz];scale=m['scale']*fac;src=Path(json.loads((HERE.parent/'a1-camera-release/published'/k/'front/input.json').read_text())['stage'])
    out=HERE/'registered_scene'/k;out.mkdir(exist_ok=True,parents=True);dest=out/'replay.usda'
    t=np.load(D/k/'trajectory.npz');q=np.load(D/k/'q-tracked.npy');roots=root_series(t,k);n=len(q);old=Usd.Stage.Open(str(src));origpaths=json.loads(src.with_name('scene-check.json').read_text())['object_matrix_max_abs'];oldroot=old.GetPrimAtPath('/World/Mechanism')
    assert oldroot;oldchild=next(path for path in origpaths if path!='/World/Mechanism');oldrel=np.linalg.solve(sample(oldroot,n),sample(old.GetPrimAtPath(oldchild),n))
    st=Usd.Stage.CreateNew(str(dest));st.GetRootLayer().subLayerPaths=[str(src)];root=st.GetPrimAtPath('/World/Mechanism')
    for child in root.GetChildren():st.OverridePrim(child.GetPath()).SetActive(False)
    write(root,roots);p=UsdGeom.Xform.Define(st,'/World/Mechanism/MatchedAsset').GetPrim();p.GetReferences().AddReference(m['asset']);M=A.copy();M[:3,:3]*=scale;write(p,M[None])
    path=str(p.GetPath())+'/'+m['link'];child=st.GetPrimAtPath(path);moves=np.stack([mo(m,h) for h in q]);write(child,np.linalg.inv(m['parent'])@moves@m['base'])
    for node in Usd.PrimRange(p):
        if node.IsA(UsdPhysics.Joint):node.SetActive(False)
        elif node.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(node).CreateRigidBodyEnabledAttr(False)
    st.GetRootLayer().Save();base=sample(root,n);newrel=np.linalg.solve(base,sample(child,n))
    def angles(S):
        S=S@np.linalg.inv(S[0]);rv=Rotation.from_matrix(S[:,:3,:3]).as_rotvec();ind=np.argmax(abs(q-q[0]));axis=rv[ind]/np.linalg.norm(rv[ind])*np.sign(q[ind]-q[0]);return np.unwrap(rv@axis)
    orig_angles=angles(oldrel);angles1=angles(newrel);e0=float(np.max(abs(orig_angles-(q-q[0]))));e1=float(np.max(abs(angles1-orig_angles)));rooterr=float(abs(base-roots).max());assert e0<1.e-5 and e1<1.e-5 and rooterr<1.e-7,(e0,e1,rooterr)
    # Native vertices from the moving prim are expressed in asset-metric coordinates.
    tri=m['v'][m['t'][m['g'][m['t'][:,0]]]]*scale;rigid=moves.copy();rigid[:,:3,3]*=scale;T=roots@A@rigid
    np.savez_compressed(out/'registration.npz',tri=tri,T=T,q=q,recorded_root=roots,placement=A,scale=scale)
    registration=dict(fits=fits,common_registration=reg.tolist(),corroboration='two independent episodes; matching full mesh; held-out wrist silhouette; ignition/flame and square stop markings',source_profiles_sha256=[sha256((bs/(s+'.json')).read_bytes()).hexdigest() for s in ('left','right')])
    (out/'registration.json').write_text(json.dumps(registration))
    rec=dict(kind='hinge',object_matrix_max_abs={'/World/Mechanism':0,path:0},moving_link=path,body='/World/Mechanism',frames=n,asset=m['asset'],source_stage=str(src),source_stage_sha256=sha256(src.read_bytes()).hexdigest(),angle_sha256=sha256(q.tobytes()).hexdigest(),max_rotation_error_rad=e1,max_root_matrix_error=rooterr,source_angle_error_rad=e0)
    (out/'scene-check.json').write_text(json.dumps(rec));print(k,e1,rooterr,flush=True)
if __name__=='__main__':
 for k in marks:stage(k)
