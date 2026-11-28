"""Re-render this saved drawer correction in a deployed Isaac 4.1 run directory."""
import argparse, hashlib, json, pathlib, shutil, subprocess
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args();here=Path(__file__).resolve().parent;cfg=json.loads((here/'config.json').read_text());k=cfg['key'];stage=a.run/'a1-five-replays'/('art_'+k)/'replay.usdc'
 assert sha(stage)==cfg['original_stage_sha256'] and sha(here/'worker.npz')==cfg['worker_sha256'] and sha(here/'replay.usda')==cfg['stage_sha256'];a.output.mkdir(exist_ok=True,parents=True)
 old=Path(cfg['views']['tasks']['stage']).parent.parent/'a1-five-replays'/('art_'+k)/'replay.usdc'
 data=(here/'replay.usda').read_text();assert '@'+str(old)+'@' in data
 corrected=a.output/'replay.usda';corrected.write_text(data.replace('@'+str(old)+'@','@'+str(stage.resolve())+'@'));shutil.copy2(here/'scene-check.json',a.output/'scene-check.json')
 views=[]
 for name,record in cfg['views'].items():
  meta=record.copy();rec=meta.pop('receipt');cal=here/name/'extrinsics.npz';assert sha(cal)==rec['inputs'][1] and sha(Path(meta['robot']))==rec['inputs'][3]
  d=a.output/name;d.mkdir(exist_ok=True);shutil.copy2(cal,d/'extrinsics.npz');meta.update(worker=str(here/'worker.npz'),stage=str(corrected.resolve()),original=str(a.output.resolve()))
  (d/'input.json').write_text(json.dumps(meta));views.append(d.resolve())
 if not a.check:
  subprocess.run(['bash',a.run/'run_env41.sh',a.run/'a1-camera-release/render.py',*views],check=True)
  for d in views:
   r=json.loads((d/'render.json').read_text());assert r['frames']==cfg['frames'] and r['inputs'][0]==cfg['worker_sha256'] and r['output_sha256']==sha(d/'pair.mp4')
if __name__=='__main__':main()
