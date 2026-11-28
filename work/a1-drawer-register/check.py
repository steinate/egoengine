from push import *
from auditgeom import raycross
from scipy.spatial import ConvexHull
from concurrent.futures import ProcessPoolExecutor
cam=np.load(run/'a1-camera-release/published'/key/'tasks/extrinsics.npz');C=np.linalg.inv(cam['T_world_from_camera_usd']);kcam=cam['K_fx_fy_cx_cy']
faces=np.load(run/'a1-slender-grip/skin-L.npz')['tri'];ed=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
corn=np.asarray(tables[key]['corners']);eq=ConvexHull(corn[:,:2]).equations
def audit(dest):
 d=Path(dest);w=np.load(d/'worker.npz');G=fk(w['local'],prior['parents'],w['world_transform']);patch=[];deep=[];shell=[];visible=[];cross=[];desk=[];gap=[]
 for f,pose in enumerate(G):
  p=sk.points(pose)*.001;loc=tr(np.linalg.inv(new[f]),p);qq=leaf.compute_closest_points(tensor(loc),nthreads=1);hit=qq['points'].numpy();dist=np.linalg.norm(loc-hit,axis=1);sd=sdf(leaf,loc)
  ct=[int(((dist[a]<.0035)&(hit[a,0]<-.141)&(loc[a,0]<=hit[a,0]+.0007)).sum()>=3) for a in sk.tip[1:4]];patch.append(sum(ct))
  close=tr(np.linalg.inv(reg['root'][f]),p);ds=sdf(housing,close)
  deep.append(max(0,-sd.min()*1000) if raycross(leaf,loc,ed) else 0);shell.append(max(0,-ds.min()*1000) if raycross(housing,close,ed) else 0)
  side=(p[:,:2]@eq[:,:2].T+eq[:,2]).max(1);desk.append(max(0,np.minimum(-side,np.median(corn[:,2])-p[:,2]).max()*1000))
  cross.append(bool(crossings(p*1000,sk,pose,'L')))
  v=tr(C[f],p);fx,fy,cx,cy=kcam[f];u=cx-fx*v[:,0]/v[:,2];y=cy+fy*v[:,1]/v[:,2];ids=np.concatenate(sk.tip[1:4]);visible.append(bool(((u[ids]>0)&(u[ids]<640)&(y[ids]>0)&(y[ids]<360)&(dist[ids]<.0035)).any()))
  gap.append(float(np.min(dist[np.concatenate(sk.tip[1:4])]))*1000)
 res=dict(two_pads=sum(i>=2 for i in patch[58:]),one_pad=sum(i>=1 for i in patch[58:]),visible=sum(visible[58:]),door_depth=round(float(max(deep)),2),cabinet_depth=round(float(max(shell)),2),table_depth=round(float(max(desk)),2),cross=sum(cross),joint_limits=joint_limits(d/'worker.npz'),contact_frames=89,grasp_gap_p95_mm=round(float(np.percentile(gap[58:],95)),2))
 (d/'metrics.json').write_text(json.dumps(res));return (d.name,res)
if __name__=='__main__':
 targets=sorted((out/'trials').glob('*')) if not args else [Path(u) for u in args]
 with ProcessPoolExecutor(5) as pool:
  for nom,res in pool.map(audit,targets):print(nom,res,flush=True)
