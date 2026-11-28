from pathlib import Path
import json,sys,importlib.util,hashlib
import numpy as np
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');D=R/'a1-generic-parcel'
source=R/'a1-coverage/build.py';saved=sys.argv;sys.argv=[str(source)]
spec=importlib.util.spec_from_file_location('source_builder',source);builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder);sys.argv=saved
builder.out=D/'pick_the_package_on_conveyor'
rows=json.loads((D/(sys.argv[1] if len(sys.argv)>1 else 'input-results.json')).read_text())
for row in rows:
 p=Path(row['output']);(p/'asset-selection.json').write_text(json.dumps({'method':'Task-level pouch asset matched to reference and checked against held-out source images; not a retained production asset-ID record','bindings':{'package_0':'long_horizon/conveyor_food/package/package_2/Aligned_obj.usd'}}))
 builder.build(row['episode'])
 z=np.load(p/'trajectory.npz');n=len(z['frame_index']);gaps={}
 for side in ['left','right']:
  q=z['states.'+side+'_gripper.position'].ravel();cuts=np.where(np.diff(np.r_[0,q<.084,0].astype(int)))[0].reshape(-1,2).tolist();gaps[side]={'min':float(q.min()),'max':float(q.max()),'closed':cuts}
 print(row['episode'],gaps,'object_scale',z['package_0/scale'][0].tolist(),flush=True)
 (p/'builder.json').write_text(json.dumps({'source':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'grippers':gaps}))
