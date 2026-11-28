"""Read-only selection plus existing extractor; no changes to IK or task configuration."""
import hashlib, io, json, subprocess, sys
from pathlib import Path
import lmdb, numpy as np, pyarrow.parquet as pq
RUN=Path('/mnt/data/pengjiaqi/egoengine-workspace/run')
EXTRACT=RUN/'a1-five-replays/scripts/extract_pair.py'
exec(EXTRACT.read_text().split('import argparse')[0])
OUT=RUN/'a1-cross-episode-check';OUT.mkdir(exist_ok=True)
KEYS=['states.left_joint.position','states.right_joint.position','actions.left_joint.position','actions.right_joint.position']
reports=[]
for direction,old in [('left_right',31),('right_left',5)]:
 task='stack_the_boxes_'+direction
 pub=Path('/sim-oss/gaoxing/InternData-A1/unzip/basic_lift2')/task
 episodes=[json.loads(s) for s in (pub/'meta/episodes.jsonl').read_text().splitlines()]
 config=Path('/sim-oss/myData-A1/Code/InternDataEngine/workflows/simbox/core/configs/tasks/basic/lift2/stack_cubes_lift')/('lr.yaml' if direction=='left_right' else 'rl.yaml')
 for raw_index in [2,3]:
  raw=Path('/manip-oss/myData-A1/sim/raw_data/lift2/stack_lift')/direction/f'{raw_index:07d}'
  with lmdb.open(str(raw/'lmdb'),readonly=True,lock=False,readahead=False,create=False) as env,env.begin() as txn:
   arrays={k:np.asarray(Safe(io.BytesIO(txn.get(k.encode()))).load()) for k in KEYS}
  n=len(arrays[KEYS[0]]);matches=[]
  for ep in episodes:
   i=ep['episode_index']
   if ep['length']!=n or i==old:continue
   parquet=pub/f'data/chunk-{i//1000:03d}/episode_{i:06d}.parquet'
   columns=pq.read_table(parquet,columns=KEYS).to_pydict()
   if all(np.array_equal(columns[k],arrays[k]) for k in KEYS):matches.append((i,parquet))
  if len(matches)!=1:raise ValueError((task,raw_index,'non-unique match',matches))
  i,parquet=matches[0];output=OUT/task/f'episode_{i:06d}';output.mkdir(parents=True,exist_ok=True)
  command=[sys.executable,str(EXTRACT),str(raw),str(parquet),str(config),'/sim-oss/myData-A1/sim/official_sim_assets','--output',str(output),'--ffprobe','/mnt/data/pengjiaqi/egoengine-workspace/egoengine/work/robodojo-human/media-bin/ffprobe']
  result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  (output/'extract.log').write_text(result.stdout)
  row={'task':task,'episode':f'episode_{i:06d}','raw':str(raw),'frames':n,'source_episode':f'episode_{old:06d}','output':str(output),'extract_returncode':result.returncode,'extractor_sha256':hashlib.sha256(EXTRACT.read_bytes()).hexdigest(),'command':command}
  if result.returncode==0:row['verification']=json.loads((output/'episode.json').read_text())
  reports.append(row);(OUT/'input-results.json').write_text(json.dumps(reports,indent=2));print(task,i,n,'extraction',result.returncode,flush=True)
