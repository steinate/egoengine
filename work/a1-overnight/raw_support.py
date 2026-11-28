"""Inventory direct table transforms and CAD bounds separately from the registered object trajectories."""
from pathlib import Path
import numpy as np,json,lmdb,pickle
from scipy.spatial.transform import Rotation as R
from pxr import Usd,UsdGeom
here=Path(__file__).resolve().parent;run=here.parent
def scan():
    plan=json.loads((here/'manifest.json').read_text());out={};assets={}
    for k,row in plan.items():
        meta=json.loads((run/'a1-camera-release/published'/k/row['view']/'input.json').read_text());raw=meta.get('raw')
        if not raw or not (Path(raw)/'lmdb/data.mdb').is_file():continue
        with lmdb.open(str(Path(raw)/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as tx:
            def get(name):
                b=tx.get(name.encode());return np.asarray(pickle.loads(b)) if b else None
            base=get('robot2env_pose');T=get('table/translation');rot=get('table/orientation');sca=get('table/scale')
            info=dict(raw=raw,robot=Path(raw).parts[5] if len(Path(raw).parts)>5 else '',robot_z=float(base[0,2,3]) if base is not None and base.ndim==3 else None,direct_table=T is not None)
            if T is not None:
                info.update(root_translation_m=T[0].tolist(),root_orientation=rot[0].tolist() if rot is not None else None,scale=sca[0].tolist() if sca is not None else None,root_max_motion_m=float(np.linalg.norm(T-T[0],axis=1).max()))
                key='table0/instance.usd';file=Path('/sim-oss/myData-A1/sim/official_sim_assets')/key
                if sca is not None and rot is not None and np.max(abs(sca[0]-[.001,.001053,.001056]))<1e-5:
                    if key not in assets:
                        stage=Usd.Stage.Open(str(file));bb=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange();assets[key]=np.array([bb.GetCorner(i) for i in range(8)])
                    qq=R.from_quat(rot[0][[1,2,3,0]]);pts=qq.apply(assets[key]*sca[0])+T[0];info.update(table0_assumed_top_m=float(pts[:,2].max()),asset_for_comparison=str(file))
            out[k]=info
    (here/'status/raw-support.json').write_text(json.dumps(out))
if __name__=='__main__':scan()
