"""Rebuild this scene in isolation with the dual-handle CAD and the previous replay's exact slider displacement."""
from drawer_identity import *
from pxr import Gf,UsdPhysics
from mechanism import matrix
def build():
    k=KEY;d=D/k;m=loadcache(D/'meshes/storagefurniture_bottom/StorageFurniture11-push.npz');t=np.load(d/'trajectory.npz');q=np.load(d/'q-tracked.npy')
    src=D.parent/'a1-five-replays'/('art_'+k)/'replay.usdc';out=HERE/'registered_scene'/k;out.mkdir(exist_ok=True,parents=True)
    dest=out/'replay.usda';st=Usd.Stage.CreateNew(str(dest));st.GetRootLayer().subLayerPaths=[str(src)]
    old=Usd.Stage.Open(str(src));oldpaths=json.loads(src.with_name('scene-check.json').read_text())['object_matrix_max_abs']
    for p in oldpaths:
        if p!='/World/Mechanism':st.OverridePrim(p).SetActive(False)
    st.OverridePrim('/World/Mechanism').SetActive(False)
    prim=UsdGeom.Xform.Define(st,'/World/MatchedCabinet').GetPrim();prim.GetReferences().AddReference(m['asset'])
    def write(p,mats):
        xf=UsdGeom.Xformable(p);xf.ClearXformOpOrder();op=xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble,'a1Replay')
        op.Set(Gf.Matrix4d(mats[0].T.tolist()))
        for i,mat in enumerate(mats):op.Set(Gf.Matrix4d(mat.T.tolist()),i)
    roots=root_series(t,k);local=roots.copy();local[:,:3,:3]*=m['scale'];write(prim,local)
    path=str(prim.GetPath())+'/'+m['link'];child=st.GetPrimAtPath(path);movers=np.stack([mo(m,v) for v in q]);write(child,np.linalg.inv(m['parent'])@movers@m['base'])
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdPhysics.Joint):p.SetActive(False)
        elif p.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
    st.GetRootLayer().Save();paths={str(prim.GetPath()):0,path:0}
    oldlink=next(p for p in oldpaths if p!='/World/Mechanism');oldmat=np.stack([np.asarray(UsdGeom.Xformable(old.GetPrimAtPath(oldlink)).ComputeLocalToWorldTransform(i)).T for i in range(len(q))]);newmat=np.stack([np.asarray(UsdGeom.Xformable(child).ComputeLocalToWorldTransform(i)).T for i in range(len(q))])
    dx0=oldmat[:,:3,3]-oldmat[0,:3,3];dx1=newmat[:,:3,3]-newmat[0,:3,3]
    err=float(np.max(np.linalg.norm(dx1-dx0,axis=1)));assert err < .00001,err
    record=dict(object_matrix_max_abs=paths,registration_mode='original recorded body root, old slider trajectory retained exactly',moving_link=path,body=str(prim.GetPath()),source_stage=str(src),source_stage_sha256=sha256(src.read_bytes()).hexdigest(),maximum_change_in_slider_displacement_m=err,slider_sha256=sha256(q.tobytes()).hexdigest(),frames=len(q),asset=m['asset'])
    (out/'scene-check.json').write_text(json.dumps(record,indent=2));print('matched two-handle scene',err)
if __name__=='__main__':build()
