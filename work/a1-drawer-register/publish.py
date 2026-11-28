"""Publish the checked episode to the original local browser and three-view sharing page."""
import base64,hashlib,json,mmap,os,shutil,subprocess,tempfile,zipfile
from pathlib import Path
key='push_the_storagefurniture_left_arm_middle';d=Path.home()/'Documents/Codex/artifacts/a1-drawer-register';dl=Path.home()/'Downloads'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tag(m,n):
 mark=f'id="{n}">'.encode();i=m.find(mark);assert i>=0;i+=len(mark);return i,m.find(b'</script>',i)
def patch_page(p,media,edit_row,task=key):
 with p.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
  i,j=tag(m,'data');rows=json.loads(m[i:j]);assert len(rows)==90;r=next(r for r in rows if r['key']==task);edit_row(r)
  changes={(i,j):json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').encode()}
  for n,path in media.items():changes[tag(m,n)]=base64.b64encode(path.read_bytes())
  with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as dest:
   last=0
   for (a,b),val in sorted(changes.items()):dest.write(m[last:a]);dest.write(val);last=b
   dest.write(m[last:]);tmp=Path(dest.name)
 with tmp.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
  for n,path in media.items():assert hashlib.sha256(base64.b64decode(m[slice(*tag(m,n))],validate=True)).hexdigest()==sha(path)
 tmp.chmod(p.stat().st_mode&0o777);os.replace(tmp,p)
def compress(dst,items):
 with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:tmp=Path(f.name)
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for p,n in items:z.write(p,n)
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 os.replace(tmp,dst)
def main():
 cfg=json.loads((d/'config.json').read_text());reg=cfg['registration'];assert sha(d/'worker.npz')==cfg['worker_sha256'] and sha(d/'replay.usda')==cfg['stage_sha256']
 for v,m in cfg['views'].items():
  rec=m['receipt'];assert rec['inputs'][:3]==[cfg['worker_sha256'],sha(d/v/'extrinsics.npz'),cfg['stage_sha256']] and sha(d/v/'pair.mp4')==rec['output_sha256'] and rec['frames']==147
 q0,qe=reg['fitted_q_m'];note=f'按本 episode 的机械臂原片校正中层抽屉，估计伸出量 {100*q0:.1f} → {100*qe:.1f} 厘米。左手抵住前板外侧推回，官方头部机位保留了画面左侧裁切。'
 reference=dl/'InternData-A1-中层抽屉-左手-复现.zip'
 def dual(r):
  original=r['config'];r['config']=dict(cfg,official_camera_verification=original['official_camera_verification'],motion={'file':'worker.npz','sha256':cfg['worker_sha256']},archive=reference.name)
  r['pushNote']=note;r['grip']='中层抽屉前板外侧';r['qa'].update(worker=cfg['worker_sha256'],reasons=[],note=note)
 def triple(r):
  r['grip']='中层抽屉前板外侧';r['graspReview']='已替换 · '+note+' 89 帧推按段均有至少两个指垫贴近前板，物体按校正轨迹回放。'
 p=dl/'InternData-A1-A基础操作-机械臂与人手对照.html';patch_page(p,{'media-'+key:d/'tasks/pair.mp4','media-'+key+'-front':d/'front/pair.mp4'},dual)
 p=dl/'InternData-A1-90项操作对照-分享版.html';patch_page(p,{'media-'+key:d/'triplet.mp4'},triple);compress(p.with_suffix('.zip'),[(p,p.name)])
 files=['config.json','scene-check.json','registration.npz','registration.json','worker.npz','replay.usda','tasks/extrinsics.npz','front/extrinsics.npz','tasks/render.json','front/render.json']
 compress(reference,[(d/n,n) for n in files]+[(Path(__file__).with_name('replay.py'),'replay.py')]+[(Path(__file__).with_name(n),'solver/'+n) for n in ['fit_drawer.py','landmarks.py','register.py','push.py','pose_drawer.py','stance.py','check.py','render_selected.py']])
if __name__=='__main__':main()
