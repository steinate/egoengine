"""Check Genie task representatives against original robot states and object channels."""
from pathlib import Path
import hashlib,json,io,threading
import numpy as np,lmdb,pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
base=Path(__file__).resolve().parent;run=base.parent
exec((run/'a1-contact-expansion/extract_pair.py').read_text().split('import argparse')[0])
cols=[f'{kind}.{side}_{part}.position' for kind in ['states','actions'] for side in ['left','right'] for part in ['joint','gripper']]
save_lock=threading.Lock()
tabs={}
for p in (base/'genie-samples/basic_tasks').glob('*/*.parquet'):
    if p.name!='episode_000000.parquet':continue
    t=pq.read_table(p,columns=cols+['frame_index','timestamp']).to_pydict()
    tabs.setdefault(len(t['frame_index']),[]).append((p,t))
source=Path('/manip-oss/myData-A1/sim/raw_data/genie1')
def inspect(p):
    try:
        m=Safe(open(p/'meta_info.pkl','rb')).load();candidates=tabs.get(m['num_steps'],[])
        if not candidates:return
        with lmdb.open(str(p/'lmdb'),readonly=True,lock=False,readahead=False,create=False) as e,e.begin() as tx:
            def read(k):return Safe(io.BytesIO(tx.get(k.encode()))).load()
            for f,t in candidates:
                dst=base/'genie-joined'/f.parent.name
                if (dst/'verified.json').exists():continue
                if not all(np.array_equal(np.asarray(read(k),'f4').ravel(),np.asarray(t[k],'f4').ravel()) for k in cols):continue
                with save_lock:
                    if (dst/'verified.json').exists():continue
                    save_match(dst,read,p,f,t,m)

            return
    except (OSError,TypeError,ValueError,KeyError):return

def save_match(dst,read,p,f,t,m):
                dst.mkdir(exist_ok=True,parents=True)
                ks=[x.decode() for g in ['object_data','scalar_data','proprio_data'] for x in m['keys'].get(g,[])]
                d={k:np.asarray(read(k)) for k in ks if k!='qvel'}
                for k in cols:d[k]=np.asarray(t[k])
                np.savez_compressed(dst/'trajectory.npz',**d,timestamp=t['timestamp'],frame_index=t['frame_index'])
                note=dict(raw=str(p),parquet=str(f),episode=int(f.stem.split('_')[-1]),frames=m['num_steps'],fields=ks,instruction=m.get('language_instruction'),initial_info=str(m.get('tpi_initial_info')),assets_metadata=m.get('collect_info',''))
                (dst/'source.json').write_text(json.dumps(note,indent=2));print(f.parent.name,p,len(t['frame_index']),flush=True)
                (dst/'verified.json').write_text(json.dumps(dict(parquet_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),trajectory_sha256=hashlib.sha256((dst/'trajectory.npz').read_bytes()).hexdigest())))
for branch in ['genie_pnp_egg_1013_left_right','genie_pnp_egg_1013_right_left']:
    sub=source/branch/'omniobject3d-egg'
    fs=sorted(sub.iterdir())
    for at in range(0,len(fs),100):
        with ThreadPoolExecutor(10) as ex:list(ex.map(inspect,fs[at:at+100]))
        if len(list((base/'genie-joined').glob('store_the_eggs*/verified.json')))==2:break
