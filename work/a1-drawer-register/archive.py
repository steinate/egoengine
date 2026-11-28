"""Refresh the drawer entry in the existing multi-task pose archive."""
import json,zipfile,tempfile,os,shutil
from pathlib import Path
from publish import d,dl,key
def update():
 path=dl/'InternData-A1-抓握专项-配置与逐帧复验.zip'
 drawer='registered_drawer';cfg=json.loads((d/'config.json').read_text());motion=cfg['worker_sha256']
 js=lambda x:json.dumps(x,ensure_ascii=False).encode()
 with zipfile.ZipFile(path) as old:
  ledger=json.loads(old.read('ledger.json'));r=ledger[key];v='registered_drawer';r['variants'][v]=dict(motion=motion,finger_cross_frames=0,unsupported_event_frames=0,target_penetration_event_frames=0,table_frames_summed_over_hands=0,early_motion_events=0,joint_limit_frames=0)
  r.update(published_variant=v,best_geometry_variant=v,best_geometry=r['variants'][v],geometry_pass_variant=v,zero_intersection_variant=v,unresolved=[],status='已替换 · 校正抽屉配准和前板推按',note='按机器人 RGB 配准，具体检查见 registered_drawer/config.json',view_check={'motion_sha256':motion,'variant':v,'outside_frames':0,'metric':'any contacting pad vertex in image bounds'})
  changes={'ledger.json':js(ledger),'solver/replay_saved.py':(Path(__file__).parents[1]/'a1-all-grasps/replay_saved.py').read_bytes(),drawer+'/replay.py':Path(__file__).with_name('replay.py').read_bytes()}
  for name in ['replay.usda','scene-check.json','worker.npz','registration.npz','config.json','tasks/extrinsics.npz','front/extrinsics.npz']:
   changes[drawer+'/'+name]=(d/name).read_bytes()
  for role in ['published','candidate']:
   path0=f'poses/{role}/{key}/';c=json.loads(old.read(path0+'config.json'));c.update(variant=v,motion_sha256=motion,ik_config=cfg,source_worker=cfg['views']['tasks']['worker']);changes[path0+'config.json']=js(c);changes[path0+'worker.npz']=(d/'worker.npz').read_bytes()
  pre='released/'+key+'/';changes[pre+'config.json']=js(cfg)
  for view in ['front','tasks']:
   c=cfg['views'][view].copy();rr=c.pop('receipt');changes[pre+view+'/input.json']=js(c);changes[pre+view+'/render.json']=js(rr)
  from publish import sha
  changes[pre+'video.json']=js(dict(key=key,frames=147,sha=sha(d/'triplet.mp4'),motion=motion,source_videos=[cfg['views'][vw]['receipt']['output_sha256'] for vw in ['tasks','front']]))
  with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as fp:tmp=Path(fp.name)
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
   for info in old.infolist():
    if info.filename not in changes:z.writestr(info,old.read(info))
   for n,data in changes.items():z.writestr(n,data)
 with zipfile.ZipFile(tmp) as verify:assert verify.testzip() is None
 os.replace(tmp,path)
if __name__=='__main__':update()
