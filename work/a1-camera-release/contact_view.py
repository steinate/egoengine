"""Project the native thumb and finger pads during each recorded interaction into the official image."""
from front import *
from contact import skin_points
def check(k,h):
 archive=run/'a1-body-contact/registered/current'/k
 src=archive if archive.exists() else run/'a1-slim/published'/k
 d=np.load(src/'worker.npz');g=h.fk(d['local'],d['world_transform']);cfg=read(src/'config.json')
 ca=np.load(root/'source/tasks'/k/'extrinsics.npz');T=ca['T_camera_cv_from_world'];K=ca['K_fx_fy_cx_cy'];ev=[]
 for e in cfg['interaction_windows']:
  s=e['side'][0].upper();b=int(e.get('begin',e.get('start',0)));z=int(e.get('end_exclusive',e.get('end',len(g))))
  V=skin_points(run,s,g[b:z]);p=V@T[b:z,:3,:3].transpose(0,2,1)+T[b:z,None,:3,3]
  uv=p[:,:,:2]/np.maximum(p[:,:,2:3],1e-7)*K[b:z,None,:2]+K[b:z,None,2:]
  inside=(p[:,:,2]>.015)&(uv[:,:,0]>=0)&(uv[:,:,0]<640)&(uv[:,:,1]>=0)&(uv[:,:,1]<360)
  # A positive usability flag is never inferred from this projection; occlusion is still possible.
  digits=e.get('digits',list(range(5)));ok=inside[:,digits].any(1)
  changes=np.where(np.diff(np.r_[False,~ok,False]))[0];spans=list(zip(changes[::2],changes[1::2]))
  ev.append(dict(side=s,begin=b,end=z,pad_visible_frames=int(sum(ok)),frames=len(ok),longest_out_of_frame=max((int(y-x) for x,y in spans),default=0),outside_ranges=[[b+int(x),b+int(y)] for x,y in spans]))
 return dict(worker_sha256=cfg['motion']['sha256'],events=ev,visible_fraction=sum(e['pad_visible_frames'] for e in ev)/max(1,sum(e['frames'] for e in ev)),longest_gap=max((e['longest_out_of_frame'] for e in ev),default=0))
if __name__=='__main__':
 h=Rig(run);proof=read(root/'official.json');write(root/'contact-visibility.json',{k:check(k,h) for k in proof})
