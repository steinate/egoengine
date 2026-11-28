"""Bounded offline queue for prepared parcel episodes. Does not publish failed jobs.
Requires the run workspace and its existing geometry/Worker dependencies.
Example: python batch_solve.py --episodes episode_000016 episode_000003 --devices 0
"""
import argparse, concurrent.futures, hashlib, json, os, subprocess, sys, time
from pathlib import Path

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/mnt/data/pengjiaqi/egoengine-workspace/run/a1-generic-parcel'));p.add_argument('--episodes',nargs='+',required=True);p.add_argument('--devices',nargs='+',default=['0']);p.add_argument('--timeout',type=int,default=300);a=p.parse_args()
 if len(set(a.episodes))!=len(a.episodes):p.error('Duplicate episodes are not allowed')
 if len(set(a.devices))!=len(a.devices):p.error('One worker per unique GPU; duplicate devices are not allowed')
 code={f:digest(a.root/f) for f in ['rule.json','solve_episode.py','temporal.py']}
 jobs=a.root/'batch';jobs.mkdir(exist_ok=True)
 def lane(device,episodes):
  result=[]
  for ep in episodes:
   if not ep.startswith('episode_') or not ep[8:].isdigit():raise ValueError(ep)
   source=a.root/'pick_the_package_on_conveyor'/ep;record={'episode':ep,'device':device,'code_hashes':code,'status':'failed'};start=time.monotonic()
   try:
    record['trajectory_sha256']=digest(source/'trajectory.npz')
    # Reuse only a completed queue record with matching source, rules, code, and output.
    receipt=jobs/(ep+'.json')
    if receipt.exists():
     old=json.loads(receipt.read_text());worker=source/'human/worker.npz'
     if old.get('code_hashes')==code and old.get('trajectory_sha256')==record['trajectory_sha256'] and old.get('status')=='geometry_candidate' and worker.exists() and digest(worker)==old.get('worker_sha256'):
      result.append(old);continue
    env={**os.environ,'CUDA_VISIBLE_DEVICES':device,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    with (jobs/(ep+'.log')).open('w') as log:
     r=subprocess.run([sys.executable,str(a.root/'solve_episode.py'),ep],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=a.timeout)
    if r.returncode:raise RuntimeError(f'Solver exit {r.returncode}; see {ep}.log')
    cfg=json.loads((source/'human/config.json').read_text());record.update(qa=cfg['qa'],worker_sha256=cfg['worker_sha256'],solver_seconds=cfg['solve_seconds'])
    record['status']='geometry_candidate' if cfg['qa']['passed_geometry_subset'] else 'geometry_rejected'
    record['visual_validation']='pending';record['physical_validation']='not_run'
   except Exception as e:record['error']=str(e)
   record['wall_seconds']=time.monotonic()-start
   tmp=jobs/(ep+'.json.tmp');tmp.write_text(json.dumps(record,indent=2));tmp.replace(jobs/(ep+'.json'));result.append(record)
  return result
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.devices)) as pool:
  futures=[pool.submit(lane,d,a.episodes[i::len(a.devices)]) for i,d in enumerate(a.devices)]
  rows=[r for f in futures for r in f.result()]
 (jobs/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps([{k:r[k] for k in ['episode','status']} for r in rows],indent=2))
if __name__=='__main__':main()
