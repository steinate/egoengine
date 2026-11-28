"""Select a fully supported contact sequence and render both original camera calibrations."""
from pathlib import Path
import json,shutil,subprocess,hashlib
out=Path(__file__).resolve().parent;run=out.parent;k='push_the_storagefurniture_left_arm_middle'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
reg=read(out/'registration.json');assert abs(reg['foot_z_m']-reg['tabletop_z_m'])<.0001
options=[]
for p in (out/'edge_stance').glob('*/metrics.json'):
 r=read(p)
 if r['two_pads']==r['visible']==89 and r['cross']==r['joint_limits']['frames']==0 and max(r['door_depth'],r['cabinet_depth'],r['table_depth'])<2:
  options.append((int(p.parent.name.split('-')[1]),int(p.parent.name.split('-')[0]),p.parent))
assert options,'no qualified pose'
_,_,src=min(options);worker=src/'worker.npz';print('Selected',src,flush=True)
views={}
for v in ['tasks','front']:
 old=run/'a1-all-grasps/released'/k/v;dst=out/v;dst.mkdir(exist_ok=True);m=read(old/'input.json');m.update(stage=str(out/'replay.usda'),original=str(out),worker=str(worker),worker_sha256=sha(worker))
 shutil.copy2(old/'extrinsics.npz',dst/'extrinsics.npz');(dst/'input.json').write_text(json.dumps(m));views[v]=m
subprocess.run(['bash',run/'run_env41.sh',run/'a1-camera-release/render.py',out/'tasks',out/'front'],check=True)
for v,m in views.items():
 d=out/v;rec=read(d/'render.json');assert rec['inputs']==[sha(worker),sha(d/'extrinsics.npz'),sha(out/'replay.usda'),sha(Path(m['robot']))] and rec['frames']==147 and rec['max_pts_error_s']<.001 and rec['max_camera_matrix_error']<1e-7 and rec['output_sha256']==sha(d/'pair.mp4');m['receipt']=rec
cfg=dict(key=k,episode='episode_000000',frames=147,worker_sha256=sha(worker),registration=reg,registration_data_sha256=sha(out/'registration.npz'),stage_sha256=sha(out/'replay.usda'),original_stage_sha256=sha(run/'a1-five-replays'/('art_'+k)/'replay.usdc'),ik=read(src/'config.json'),geometry=read(src/'metrics.json'),views=views)
shutil.copy2(worker,out/'worker.npz');(out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
