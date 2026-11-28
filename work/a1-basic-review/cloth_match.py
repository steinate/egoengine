"""Join a released garment episode to its original simulation cache by both arms."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq
from pxr import Usd, UsdGeom

root = Path('/sim-oss/myData-A1/Code/Garment/assets')
pub = Path('/sim-oss/gaoxing/InternData-A1/unzip/basic_lift2')
dest=Path(__file__).resolve().parent
for task, folders in [('fold_short_pants',['fold_short_pants']),('fold_short_shirts',['fold_short_shirts']),('fold_towels',['fold_towels']),('fold_long_shirts',['long_shirt','long-shirt-1','long-shirt-1-1000','long_shirt_1000','long_shirt_augmented_1000','long_shirt_augmented_1000_1'])]:
    paths=[]
    for folder in folders:
        paths.extend(sorted((root/folder/'npz').glob('*.npz')))
    # Fingerprint motion at multiple frames, then confirm every value and match the USD.
    cols=['states.left_joint.position','states.right_joint.position','states.left_gripper.position','states.right_gripper.position']
    def key(parts):
        v=np.concatenate([a[:32].reshape(32,-1) for a in parts],axis=1).astype('<f4')
        return hashlib.sha256(v.tobytes()).digest()
    by_key={}
    for path in paths:
        usd=path.parent.parent/'usd'/(path.stem+'.usd')
        if not usd.is_file():continue
        with np.load(path) as f:
            if 'joint_q' not in f:continue
            q=f['joint_q']
        if q.ndim!=2 or q.shape[1]<15 or len(q)<32:continue
        by_key.setdefault(key([q[:,:6],q[:,8:14],q[:,6:7],q[:,14:15]]),[]).append(path)
    found=False
    for p in sorted((pub/task/'data').glob('*/episode_*.parquet')):
        d=pq.read_table(p,columns=cols+['frame_index','timestamp']).to_pydict()
        arr=[np.array(d[k],dtype=np.float32) for k in cols]
        matches=[]
        for path in by_key.get(key(arr),[]):
            q=np.load(path)['joint_q']
            parts=[q[:,:6],q[:,8:14],q[:,6:7],q[:,14:15]]
            if all(np.array_equal(a.reshape(len(a),-1),b) for a,b in zip(arr,parts)):
                matches.append(path)
        if not matches:continue
        path=matches[0]
        usd=path.parent.parent/'usd'/(path.stem+'.usd')
        stage=Usd.Stage.Open(str(usd));mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'))
        if not mesh or mesh.GetPointsAttr().GetNumTimeSamples()<2:continue
        report=dict(task=task,episode=int(p.stem.split('_')[-1]),frames=len(arr[0]),parquet=str(p),asset=str(usd),npz=str(path),matches=[str(x) for x in matches],mesh_samples=mesh.GetPointsAttr().GetNumTimeSamples(),robot=str(pub/task/'videos'/p.parent.name/'images.rgb.head'/(p.stem+'.mp4')))
        (dest/(task+'.json')).write_text(json.dumps(report,indent=2))
        print(report,flush=True);found=True;break
    if not found:print('Unmatched',task,len(paths),flush=True)
