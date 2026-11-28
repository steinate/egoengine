from pose_drawer import *
from scipy.spatial.transform import Rotation
from review import crossings
def orth(a,b):
 a=unit(a);b=unit(b-a*(a@b));return np.stack((a,b,np.cross(a,b)),axis=1)
va=asset['v']*asset['scale']*reg['mesh_scale_factor'];tri=asset['t'];moving=asset['g'][tri[:,0]];leaf=objtree(va,tri[moving]);housing=objtree(va,tri[~moving])
J=[names.index('L_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
fr=85;wrist=gs[:,j]
def shape(blend):
 raw=x[fr:fr+1].copy();fingers(raw,J,prior['rest'][J,:3,:3],np.array([blend]));G=fk(raw,prior['parents'],z['world_transform'])[0]
 P=tr(np.linalg.inv(G[j]),sk.points(G)*.001)
 tip=np.stack([P[ids].mean(0) for ids in sk.tip])
 base=np.stack([tr(np.linalg.inv(G[j]),G[a,:3,3]) for a in J[::3]])
 v=tip[1:4].mean(0)-base[1:4].mean(0);return P,orth(v,np.cross(v,base[1]-base[4])),raw[0,J,:3,:3]
def sdf(tree,p):return tree.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy()
cam_np=np.load(run/'a1-camera-release/published'/key/'tasks/extrinsics.npz')
cam_T=cam_np['T_world_from_camera_usd'];cam_K=cam_np['K_fx_fy_cx_cy']
def search():
 checks=[]
 for blend in [.3,.65,.9,1.]:
  p,b,ref=shape(blend)
  padid=np.concatenate(sk.tip[1:4])
  for sign in [-1,1]:
   for ang in np.arange(-105,106,15):
    direction=np.array([0,np.sin(np.deg2rad(ang)),np.cos(np.deg2rad(ang))])
    for incline in [-12,0,12,22]:
     f=direction+np.array([np.tan(np.deg2rad(incline)),0,0])
     M=orth(f,np.array([sign,0,0]))@b.T;P=p@M.T
     center=P[padid].mean(0)
     for y0 in [-.095,-.088,-.078]:
      for z0 in [.006,.022,.035]:
       off=np.array([0.,y0-center[1],z0-center[2]])
       # Slide only along the prismatic axis until the first actual hand vertex reaches the CAD.
       pp=P+off;rays=np.zeros((len(pp),6));rays[:,0]=-.19;rays[:,1:3]=pp[:,1:3];rays[:,3]=1.
       hit=leaf.cast_rays(tensor(rays),nthreads=1)['t_hit'].numpy()+rays[:,0]
       if not np.isfinite(hit[padid]).any():continue
       off[0]=np.min(hit-P[:,0])+.0002;pp=P+off
       sd=leaf.compute_distance(tensor(pp),nthreads=1).numpy()
       counts=sum((sd[idx]<.0035).sum()>=3 for idx in sk.tip[1:4])
       if counts<2:continue
       rel=np.eye(4);rel[:3,:3]=M;rel[:3,3]=off
       refw=new[[58,100,146]]@rel;dist=np.linalg.norm(refw[:,:3,3]-wrist[[58,100,146],:3,3],axis=1).max()
       angerr=R.from_matrix(refw[:,:3,:3].transpose(0,2,1)@wrist[[58,100,146],:3,:3]).magnitude().max()
       # Keep enough reach for the endpoint and point fingers toward the upper portion of the front panel.
       shoulder=gs[[58,100,146],names.index('L_Upperarm'),:3,3];reach=np.linalg.norm(refw[:,:3,3]-shoulder,axis=1).max()
       cost=dist*12+angerr*1.6+max(0,reach-.53)*60-.45*counts-.0004*(sd<.0035).sum()+max(0,-np.cos(np.deg2rad(ang)))*1.5
       cc=np.linalg.inv(cam_T[58]);vp=tr(cc,tr(new[58],pp))
       u=cam_K[58,2]-cam_K[58,0]*vp[:,0]/vp[:,2]
       clearpads=sum(((u[a]>6)&(sd[a]<.0035)).sum()>=4 for a in sk.tip[1:4])
       if clearpads<2:continue
       cost-=.018*np.mean(np.clip(u,-30,60))+.012*min(40,max(u[padid]))
       checks.append((cost,rel,ref,dict(blend=blend,angle=float(ang),incline=incline,sign=sign,y=y0,z=z0)))
 return sorted(checks,key=lambda a:a[0])
def build():
 opts=search();print('options',len(opts),flush=True);kept=[]
 for cost,rel,ref,params in opts:
  if any(np.linalg.norm(rel[:3,3]-r[:3,3])<.016 and R.from_matrix(r[:3,:3].T@rel[:3,:3]).magnitude()<.45 for r in kept):continue
  kept.append(rel);n=len(kept)-1
  dest=out/'edge_trials'/str(n);dest.mkdir(exist_ok=True,parents=True)
  local=x.copy();frames=np.arange(len(x));w=ease((frames-6)/51)
  goal=new@rel;goal[:,:3,3]+=new[:,:3,0]*(-.035*(1-ease((frames-35)/22)))[:,None]
  final=wrist.copy();final[:,:3,3]+=(goal[:,:3,3]-wrist[:,:3,3])*w[:,None]
  final[:,:3,:3]=wrist[:,:3,:3]@R.from_rotvec(R.from_matrix(wrist[:,:3,:3].transpose(0,2,1)@goal[:,:3,:3]).as_rotvec()*w[:,None]).as_matrix()
  realize(local,gs,'L',final);fingers(local,J,ref,w)
  np.savez_compressed(dest/'worker.npz',**dict(z,local=local))
  (dest/'config.json').write_text(json.dumps(dict(params=params,wrist_in_drawer_m=rel.tolist(),finger_rotation=ref.tolist(),source_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'))))
  if len(kept)>=12:break
if __name__=='__main__':build()
