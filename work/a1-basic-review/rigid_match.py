"""Recover object observations for a small matched subset without bulk downloading episodes."""
from pathlib import Path
import sys,json,io,hashlib
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
import numpy as np,lmdb
base=Path(__file__).resolve().parent
run=base.parent
exec((run/'a1-contact-expansion/extract_pair.py').read_text().split('import argparse')[0])
pub=Path('/sim-oss/gaoxing/InternData-A1/unzip/basic_lift2')
raw=Path('/manip-oss/myData-A1/sim/raw_data/lift2')
names={'collect_the_shoes':'collect_two_shoes_1019','organize_the_alarm_clocks':'collect_two_alarm_clocks_1019','organize_colorful_cups':'organize_colorful_cups_1019','select_a_drink':'put_drink_on_basket_1019','sort_the_table_waste':'sort_waste_1019','pick_the_priced_item':'purchase_gift_box_1019','track_the_targets':'track_v2'}
gen=Path('/manip-oss/genmanip/demonstrations/SimBox/Lift2')
names['organize_the_brushes']='oil_painting_recognition'
cols=[f'{kind}.{side}_{part}.position' for kind in ['states','actions'] for side in ['left','right'] for part in ['joint','gripper']]
def as_np(v):
    return np.asarray(v,dtype=np.float32)
def run_task(task):
    sub=(gen if task=='organize_the_brushes' else raw)/names[task]; sub=sub/'render' if (sub/'render').is_dir() else sub
    episodes={}
    for row in (pub/task/'meta/episodes.jsonl').read_text().splitlines():
        d=json.loads(row);episodes.setdefault(d['length'],[]).append(d['episode_index'])
    allkeys=[]
    for p in sorted(sub.iterdir())[:24]:
        if not (p/'lmdb/data.mdb').exists():continue
        with lmdb.open(str(p/'lmdb'),readonly=True,lock=False,readahead=False,create=False) as env,env.begin() as tx:
            def load(k):return Safe(io.BytesIO(tx.get(k.encode()))).load()
            if any(tx.get(k.encode()) is None for k in cols):continue
            arms={k:as_np(load(k)) for k in cols};n=len(arms[cols[0]])
            for ep in episodes.get(n,[]):
                parquet=pub/task/'data'/('chunk-%03d'%(ep//1000))/('episode_%06d.parquet'%ep)
                data=pq.read_table(parquet,columns=cols+['timestamp','frame_index']).to_pydict()
                if not all(np.array_equal(arms[k].ravel(),as_np(data[k]).ravel()) for k in cols):continue
                keys=[s.decode() for s in tx.cursor().iternext(keys=True,values=False)]
                states={}
                for k in keys:
                    if '/obj_pose/' in k or k.endswith(('/translation','/orientation','/scale')) or k in ['camera2env_pose','robot2env_pose','observation/robot/ee_pose_state','tcp_3d_trace','observation/robot/robot2env_pose']:
                        try:
                            v=np.asarray(load(k))
                            if v.dtype.kind in 'fiu' and v.shape and len(v) in (n,3*n):states[k]=v
                        except (ValueError,TypeError,IndexError):continue
                folder=base/'matched_rigid'/task;folder.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(folder/'trajectory.npz',**arms,**states,frame_index=data['frame_index'],timestamp=data['timestamp'])
                info=dict(episode=ep,raw=str(p),parquet=str(parquet),frames=n,fields=list(states),objects=[k for k in states if k.endswith(('/position','/translation'))],arm_fields_equal=cols)
                (folder/'source.json').write_text(json.dumps(info,indent=2));print(task,ep,'objects',len(info['objects']),flush=True);return
    print(task,'no exact eight-field match in first 24 records',flush=True)
def safe(t):
    try:run_task(t)
    except Exception as e:print(t,str(e),flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(safe,sys.argv[1:] or names))
