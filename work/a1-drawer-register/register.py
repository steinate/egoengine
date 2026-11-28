from landmarks import *
from scipy.optimize import least_squares, minimize_scalar
from scipy.ndimage import median_filter
from pxr import Gf
from hashlib import sha256
# Coordinates refer to the 640 x 360 head crop. Fit to fixed visible native cabinet landmarks.
xyz=np.array([[.1424,-.1008,.1985],[.1424,-.1008,-.2018],[-.0999,-.1008,-.2018],[-.1362,-.0993,.194],[-.1362,-.0993,.117],[-.1362,-.0993,-.0154]])
pixels=np.array([[199,24],[225,199],[161,261],[71,42],[90,102],[119,188]])
def mat(f,v):
 M=roots[f].copy();M[:3,3]+=v[:3];M[:3,:3]=Rotation.from_rotvec([0,0,v[3]]).as_matrix()@M[:3,:3];return M
def pix(f,v,P,q=0):
 xyz=tp(np.linalg.inv(ex[f])@mat(f,v),P+q*m['axis']);return np.stack([K[0,2]-K[0,0]*xyz[:,0]/xyz[:,2],K[1,2]+K[1,1]*xyz[:,1]/xyz[:,2]],1)
v=least_squares(lambda u:np.r_[(pix(0,u,xyz)-pixels).ravel(),15*u[3]],np.zeros(4),bounds=([-.08,-.08,-.08,-.18],[.08,.08,.08,.18]),loss='soft_l1').x
pts0=np.float32([[8,133],[51,226]])
# Track the two outside corners of the moving board, at source resolution; repeat backwards independently.
def track(order,start):
 outp={};pt=start[:,None]*2
 for i in order:
  cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=cap.read();assert ok;gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
  if outp:
   pp,status,err=cv2.calcOpticalFlowPyrLK(prev,gray,pt,None,winSize=(23,23),maxLevel=3)
   assert status.all(),i
   pt=pp
  outp[i]=pt[:,0].copy()/2;prev=gray
 return np.stack([outp[i] for i in sorted(outp)])
N=len(ex);last=np.float32([[86,107],[114,188]])
forward=track(range(N),pts0);back=track(range(N-1,-1,-1),last)
# Use per-sequence tracks for independent slope checks. Q is fitted against the observed board, without retiming.
# Score the light side panel against the dark face along the moving exterior edge.
# Sequence optimization prevents the stationary upper/lower drawer edges taking over.
grid=np.linspace(0,1,181);seg=pts0[None]+grid[:,None,None]*(last-pts0)[None]
fraction=np.linspace(.1,.86,26)
line=seg[:,0,None,:]+(seg[:,1]-seg[:,0])[:,None,:]*fraction[None,:,None]
cost=[]
for i in range(N):
 frame=cv2.cvtColor(source_frame(i),cv2.COLOR_BGR2GRAY).astype('f')
 def val(offset):
  return cv2.remap(frame,(line[:,:,0]+offset).astype('f'),line[:,:,1].astype('f'),cv2.INTER_LINEAR)
 contrast=np.mean(np.clip((val(3)-val(-3))/130,0,1),axis=1)
 dist=np.mean(abs(val(2)-val(-2)),axis=1)
 cost.append(1-contrast+.0015*np.minimum(50,abs(seg[:,0,0]-forward[i,0,0])))
cost=np.array(cost);cost[0]+=abs(grid)*20;cost[-1]+=abs(1-grid)*20;links=[]
state=cost[0];step=grid[None,:]-grid[:,None]
transition=(step/.065)**2*.09+np.maximum(-step-.014,0)*18
for row in cost[1:]:
 vals=state[:,None]+transition;links.append(vals.argmin(0));state=vals.min(0)+row
j=int(state.argmin());path=[j]
for link in links[::-1]:j=int(link[j]);path.append(j)
positions=seg[np.array(path[::-1])]
board=np.array([[-.1362,-.0993,.1122],[-.1362,-.0993,-.0111]])
q=np.array([minimize_scalar(lambda s:((pix(i,v,board,s)-p)**2).sum(),bounds=(-.012,.3),method='bounded').x for i,p in enumerate(positions)])
q=median_filter(q,3,mode='nearest')
old=np.load(d/'q-tracked.npy')
def er(uu,qq):
 return np.array([np.linalg.norm(pix(i,uu,board,z)-y,axis=1) for i,(z,y) in enumerate(zip(qq,positions))])
newerr=er(v,q);olderr=er(np.zeros(4),old)
print('root',v,'static error',np.linalg.norm(pix(0,v,xyz)-pixels,axis=1).round(1),'track endpoints',forward[-1],back[0],'q',q[[0,50,100,-1]],'errors',np.percentile(newerr,[50,95,100]),flush=True)
rep=dict(task=key,method='CAD static corners and two drawer front corner RGB tracks in the published head camera',root_offset_world_m=v[:3].tolist(),yaw_rad=v[3],static_landmarks=xyz.tolist(),static_image_px=pixels.tolist(),static_residual_px=np.linalg.norm(pix(0,v,xyz)-pixels,axis=1).tolist(),old_q_m=old[[0,-1]].tolist(),fitted_q_m=q[[0,-1]].tolist(),corner_error_p95_px=[np.percentile(olderr,95),np.percentile(newerr,95)],rejected_unconstrained_LK_disagreement_px=float(np.linalg.norm(forward-back,axis=2).max()),source_video_sha256=sha256(Path(source['video']).read_bytes()).hexdigest())
# Resolve the single-view depth/scale ambiguity using the measured tabletop as a support plane.
table=np.asarray(json.load(open(out.parent/'a1-camera-release/tables.json'))[key]['corners'])
plane=float(np.median(table[:,2]));eye=ex[0,:3,3];foot=float(tp(mat(0,v),m['v']*m['scale'])[:,2].min())
scale=(eye[2]-plane)/(eye[2]-foot)
rig=np.stack([mat(i,v) for i in range(N)]);rig[:,:3,3]=eye+scale*(rig[:,:3,3]-eye)
rep.update(tabletop_z_m=plane,registered_scale_factor=scale,fitted_q_m=(q[[0,-1]]*scale).tolist(),foot_z_m=float(tp(rig[0],m['v']*m['scale']*scale)[:,2].min()))
(out/'registration.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(out/'registration.npz',q=q*scale,mesh_scale_factor=scale,old_q=old,root=rig,original_root=roots,front_corner_tracks=positions)
st=Usd.Stage.CreateNew(str(out/'replay.usda'));original=D.parent/'a1-five-replays'/('art_'+key)/'replay.usdc';st.GetRootLayer().subLayerPaths=[str(original)];paths={}
for path,transforms in [('/World/Mechanism',np.stack([rig[i]@np.diag([m['scale']*scale]*3+[1]) for i in range(N)])),('/World/Mechanism/'+m['link'],np.stack([np.linalg.inv(m['parent'])@mo(m,dist)@m['base'] for dist in q]))]:
 attr=st.GetPrimAtPath(path).GetAttribute('xformOp:transform:a1Replay')
 for n,M in enumerate(transforms):attr.Set(Gf.Matrix4d(M.T.tolist()),n)
 attr.Set(Gf.Matrix4d(transforms[0].T.tolist()));paths[path]=0
st.GetRootLayer().Save();(out/'scene-check.json').write_text(json.dumps(dict(object_matrix_max_abs=paths)))
sheet=[]
for f in [0,95,123,146]:
 im=source_frame(f);rgb,mask,_=render(m,mat(f,v),K,ex[f],q[f],W,H);im[cv2.Canny(rgb,20,40)>0]=[0,200,0];im[cv2.Canny((mask==2).astype('B')*255,10,30)>0]=[220,0,220];sheet.append(im[:280,:250])
cv2.imwrite(str(out/'registered.jpg'),np.hstack(sheet))
