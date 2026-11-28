"""Validate camera/scene/video receipts and package frame-synchronous pixels."""
from pathlib import Path
import subprocess,json,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
art=Path.home()/'Documents/Codex/artifacts';base=art/'a1-all-grasps'
original={x['key']:x for x in json.loads((art/'a1-three-view-review/entries.json').read_text())}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make(p):
 d=p.parent;k=d.name;row=original[k];n=row['frames'];clip=d/'triplet.mp4'
 views=[row['recorded_view'],'front'];source_videos=[json.loads((d/v/'render.json').read_text())['output_sha256'] for v in views]
 if (d/'video.json').exists() and json.loads((d/'video.json').read_text()).get('source_videos')==source_videos and json.loads((d/'video.json').read_text()).get('motion')==sha(d/'worker.npz') and json.loads((d/'video.json').read_text())['sha']==sha(clip):return
 inputs=[]
 for v in [row['recorded_view'],'front']:
  q=d/v;r=json.loads((q/'render.json').read_text());orig=row['config']['views'][v];inputs.append(q/'pair.mp4')
  approved_stage=orig['stage_sha256']
  if k=='push_the_storagefurniture_left_arm_middle' and d.parent.name=='overnight_registered':
   registration=art/'a1-drawer-register'
   approved_stage=json.loads((registration/'config.json').read_text())['stage_sha256']
   assert sha(registration/'replay.usda')==approved_stage
  if json.loads((d/'config.json').read_text()).get('scene_override'):
   registration=art/'a1-overnight/registered_scene'/k
   receipt=json.loads((registration/'scene-check.json').read_text())
   assert receipt['source_stage_sha256']==approved_stage and receipt['frames']==n
   sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'a1-overnight'))
   from registered_integrity import check_receipt
   assert check_receipt(receipt)
   if receipt.get('kind')!='hinge':assert k=='push_the_storagefurniture_left_arm_bottom' and Path(receipt['asset']).parent.name=='StorageFurniture11'
   assert json.loads((q/'input.json').read_text())['stage'].endswith('/registered_scene/'+k+'/replay.usda')
   approved_stage=sha(registration/'replay.usda')
  assert r['inputs']==[sha(d/'worker.npz'),orig['camera_sha256'],approved_stage,orig['robot_sha256']]
  assert sha(q/'extrinsics.npz')==orig['camera_sha256'] and r['output_sha256']==sha(q/'pair.mp4') and r['frames']==n
  assert r['max_pts_error_s']<.001 and r['max_camera_matrix_error']<1e-7
 subprocess.run(['ffmpeg','-loglevel','error','-y','-threads','2','-i',inputs[0],'-threads','2','-i',inputs[1],'-filter_complex_threads','1','-filter_complex','[1:v]crop=640:360:640:0[f];[0:v][f]hstack,setsar=1','-an','-fps_mode','passthrough','-c:v','libx264','-threads','2','-crf','16','-preset','veryfast','-movflags','+faststart',clip],check=True)
 stats=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames:frame=best_effort_timestamp_time','-of','json',clip]));s=stats['streams'][0]
 assert (s['width'],s['height'],int(s['nb_frames']))==(1920,360,n) and max(abs(float(f['best_effort_timestamp_time'])-i/30) for i,f in enumerate(stats['frames']))<.001
 (d/'video.json').write_text(json.dumps(dict(key=k,frames=n,sha=sha(clip),motion=sha(d/'worker.npz'),source_videos=source_videos)))
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:list(pool.map(make,(base/'released').glob('*/verified.json')))
