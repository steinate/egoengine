"""Check source-space placement, binocular eye origin and table orientation independently of the video encoder."""
from pathlib import Path
import sys,json
from pxr import Usd,UsdGeom,Gf
import numpy as np
base=Path(__file__).resolve().parent;run=base.parent
sys.path.insert(0,str(run/'human41'))
from human_control import Human
h=Human()
def mat(p):return np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
def check(key):
    folder=base/key;info=json.loads((folder/'fit.json').read_text());scene=Usd.Stage.Open(str(folder/'scene.usda'));scene.SetEditTarget(scene.GetSessionLayer())
    clone=UsdGeom.Xform.Define(scene,'/RobotView');clone.GetPrim().GetReferences().AddInternalReference('/World');clone.AddTranslateOp().Set((150,0,0))
    d=np.load(folder/'worker.npz');h.world=d['world_transform'];camera=d['ego'];n=info['frames']
    source=Usd.Stage.Open(info['source'])
    motion=np.load(folder/'motion.npz');tracks=[(k,scene.GetAttributeAtPath(path),motion[k]) for k,path in info['paths'].items()]
    if info['kind']=='rigid':
        layout=json.loads((run/'a1-basic-review'/key/'retarget.json').read_text());objects=np.load(run/'a1-basic-review'/key/'objects.npz')
    points=np.array(info['table_corners']);screen=(points-camera[:3,3])@camera[:3,:3];x,y=screen[:,0]/-screen[:,2],screen[:,1]/-screen[:,2]
    right=np.array(info['right']);edge=points[1:]-points[0];j=int(np.argmax(np.abs(edge@right)/np.linalg.norm(edge,axis=1)))+1
    slope=abs(np.rad2deg(np.arctan((y[j]-y[0])/(x[j]-x[0]))))
    eye=tilt=yaw=src_err=twin_err=0
    for i in sorted(set([0,n//4,n//2,3*n//4,n-1])):
        g=h.fk(d['local'][i].astype(float))
        midpoint=g[[h.idx('L_Eye'),h.idx('R_Eye')],:3,3].mean(0);eye=max(eye,np.linalg.norm(midpoint-camera[:3,3]))
        chest=g[h.idx('NeckTwist01'),:3,3]-g[h.idx('Hip'),:3,3];tilt=max(tilt,np.rad2deg(np.arccos(np.clip(chest[2]/np.linalg.norm(chest),-1,1))))
        # Chest yaw from thorax-local rest orientation, unaffected by independent clavicle movement.
        rest=h.fk(h.rest);j_sp=h.idx('Spine02')
        rest_right=rest[h.idx('R_Upperarm'),:3,3]-rest[h.idx('L_Upperarm'),:3,3]
        chest_right=g[j_sp,:3,:3]@rest[j_sp,:3,:3].T@rest_right;chest_right[2]=0
        yaw=max(yaw,np.rad2deg(np.arccos(np.clip(chest_right@right/np.linalg.norm(chest_right),-1,1))))
        for k,a,M in tracks:a.Set(Gf.Matrix4d(M[i].T.tolist()))
        for k,a,M in tracks:
            p=a.GetPrim();path=str(p.GetPath());twin=mat(scene.GetPrimAtPath(path.replace('/World/','/RobotView/',1))).copy()
            A=mat(p);twin[:3,3]-=[150.,0.,0.];twin_err=max(twin_err,np.max(abs(twin-A)))
            if info['kind']=='legacy':
                ref=np.asarray(UsdGeom.Xformable(source.GetPrimAtPath(path)).ComputeLocalToWorldTransform(i)).T
            elif info['kind']=='rigid' and k in layout['paths']:ref=objects[k][i]
            elif info['kind']=='cloth':
                pth='/root/model/shapes/'+('shape_27/instance_0' if path.endswith('Table') else path.split('/World/Robot/')[1])
                ref=np.asarray(UsdGeom.Xformable(source.GetPrimAtPath(pth)).ComputeLocalToWorldTransform(i+1)).T
            else:continue
            src_err=max(src_err,np.max(abs(ref-A)))
    result=dict(fit_token=(folder/"fit.json").stat().st_mtime_ns,frames=n,eye_error_m=float(eye),torso_angle_deg=float(tilt),torso_yaw_deg=float(yaw),table_edge_screen_deg=float(slope),maximum_twin_matrix_error=float(twin_err),maximum_source_matrix_error=float(src_err))
    print(key,result,flush=True)
    assert eye<1e-5 and tilt<.02 and yaw<.8 and slope<.001 and twin_err<1e-6 and src_err<1e-5,result
    (folder/'layout-check.json').write_text(json.dumps(result))
for r in json.loads((base/'tasks.json').read_text()):
    try:check(r['key'])
    except Exception:
        import traceback;traceback.print_exc()
