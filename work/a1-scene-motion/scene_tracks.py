"""Check whether the previous gallery renderer actually drove each composed USD transform."""
import json
from pathlib import Path
import numpy as np
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
from pxr import Usd,UsdGeom
root=Path(__file__).resolve().parent
cases=json.loads((root/'inputs.json').read_text());out={}
for k,views in sorted(cases.items(),key=lambda item:not item[0].startswith(('rotate_','pour_water'))):
    m=next(iter(views.values()));n=m['frames']
    try:
        stage=Usd.Stage.Open(m['stage'],Usd.Stage.LoadNone)
        layout=Path(m['layout']) if m['layout'] else None
        orig=Path(m['original'])
        tracked={}; skipped={};found=[];cloth=False
        if layout:
            fit=json.loads((layout/'fit.json').read_text())
            with np.load(layout/'motion.npz') as moves:
                for name,path in fit['paths'].items():
                    if path.startswith('/World/Robot/') or path.startswith('/World/Head.'):continue
                    tracked[path]=moves[name]
            cloth=fit['kind']=='cloth'
        elif (orig/'scene-check.json').exists():
            check=json.loads((orig/'scene-check.json').read_text())
            for path in check['object_matrix_max_abs']:
                if path.startswith('/World/Robot') or path=='/World/Head': continue
                prim=stage.GetPrimAtPath(path)
                if not prim:skipped[path]='missing prim';continue
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                    attr=op.GetAttr()
                    if attr.GetNumTimeSamples()<2:continue
                    pname=str(attr.GetPath());matrix=np.stack([np.asarray(op.GetOpTransform(i)).T for i in range(n)])
                    if not np.max(abs(matrix-matrix[0]))>1e-6:continue
                    tracked[pname]=matrix
                    if attr.GetName()!='xformOp:transform:a1Replay':skipped[pname]='ignored animated operation in old renderer'
        else:
            paths=json.loads((orig/'retarget.json').read_text())['paths']
            with np.load(orig/'objects.npz') as moves:
                for name,path in paths.items():tracked[path+'.xformOp:transform:episode']=moves[name]
        for path,M in tracked.items():
            if not np.isfinite(M).all() or len(M)!=n:skipped[path]='invalid array';continue
            delta=float(np.max(abs(M-M[0])))
            if delta<1e-6:continue
            attr=stage.GetAttributeAtPath(path)
            ops=[str(o.GetAttr().GetPath()) for o in UsdGeom.Xformable(attr.GetPrim()).GetOrderedXformOps()] if attr else []
            if path not in ops:skipped[path]='outside active xformOpOrder'
            rel=M[:,:3,:3]@np.linalg.inv(M[0,:3,:3])
            deg=float(np.rad2deg(np.arccos(np.clip((np.trace(rel,axis1=1,axis2=2)-1)/2,-1,1))).max())
            found.append(dict(path=path,local_translation_span=float(np.linalg.norm(M[:,:3,3]-M[0,:3,3],axis=1).max()),rotation_deg=deg))
        out[k]=dict(frames=n,animated=found,old_renderer_issues=skipped,cloth=cloth)
    except Exception as exc:out[k]=dict(error=repr(exc))
    (root/'scene_tracks.json').write_text(json.dumps(out,indent=1))
    print('AUDIT',k,len(out),flush=True)
app.close()
