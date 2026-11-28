"""Retarget a matched, deforming garment episode to the native Worker skeleton."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from pxr import Usd, UsdGeom
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

base=Path(__file__).resolve().parent
run=base.parent
sys.path[:0]=[str(run/'a1-worker-contact'),str(run/'task-pairs'),str(run/'human41')]
from human_control import Human
from camera_frame import eye_camera,pose_head
from worker_pads import Arm,IDLE,CLOSED,FINGER_LOW,FINGER_HIGH,fingers,tip_local,rot
from reach import realize
task=sys.argv[1]
report=json.loads((base/(task+'.json')).read_text())
dest=base/task
dest.mkdir(exist_ok=True)
stage=Usd.Stage.Open(report['asset'])
cloth=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'))
n=report['frames']
indices=np.arange(n)+1
mesh=np.array([np.asarray(cloth.GetPointsAttr().Get(int(i))) for i in indices])
# Rotate world axes once for the existing upright Worker IK convention.
canonical=rot(2,np.pi/2)
def path(i,arm):
    return stage.GetPrimAtPath(f'/root/model/shapes/shape_{i}/instance_{arm}')
def world_tip(arm):
    tips=[]
    for i in [16,18]:
        p=path(i,arm)
        v=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(1))
        tip=v[v[:,0]>v[:,0].max()-.007].mean(0)
        mats=np.array([np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(int(j))) for j in indices])
        tips.append(np.einsum('i,nij->nj',tip,mats[:,:3,:3])+mats[:,3,:3])
    return (tips[0]+tips[1])*.5
h=Human()
body=pose_head(h,h.rest,24)
g=h.fk(body)
q=np.load(report['npz'])
targets={};values={};contact={};anchors={}
for a,side in enumerate(['L','R']):
    tcp=world_tip(a)
    close=q['openness'][:,a]<.5
    spans=np.flatnonzero(np.diff(np.r_[False,close,False])).reshape(-1,2)
    target=tcp.copy()
    chosen=[]
    for begin,end in spans:
        if end-begin<4:continue
        samples=np.linspace(begin,end-1,min(50,end-begin)).astype(int)
        dist=np.linalg.norm(mesh[samples]-tcp[samples,None,:],axis=-1)
        v=int(np.argmin(np.median(dist,axis=0)+.5*np.mean(dist,axis=0)))
        weight=np.clip(np.minimum((np.arange(n)-begin+10)/10,(end+9-np.arange(n))/10),0,1)
        weight=weight*weight*(3-2*weight)
        target=target*(1-weight[:,None])+mesh[:,v]*weight[:,None]
        chosen.append(dict(begin=int(begin),end=int(end),vertex=v,source_tip_to_vertex_median_m=float(np.median(dist[:,v]))))
    anchors[side]=chosen
    sign=1 if side=='R' else -1
    orientation=rot(2,-sign*.19)@rot(0,-.65)@np.array([[0,0,-sign],[0,1,0],[sign,0,0.]])
    def loss(v):
        tips=tip_local(h,side,v)
        return np.r_[(tips[0]-tips[1])*360,(v-CLOSED)*.65]
    pinch=least_squares(loss,CLOSED,bounds=(FINGER_LOW,FINGER_HIGH),max_nfev=70).x
    flex=gaussian_filter1d(1-q['openness'][:,a].astype(float),2,mode='nearest')
    lookup={}
    for t in np.unique(flex.round(3)):
        f=IDLE+(pinch-IDLE)*t
        lookup[t]=(f,tip_local(h,side,f)[:2].mean(0))
    v,offset=zip(*(lookup[t] for t in flex.round(3)))
    H=np.repeat(np.eye(4)[None],n,axis=0)
    H[:,:3,:3]=orientation
    H[:,:3,3]=target@canonical.T-np.array(offset)@orientation.T
    targets[side]=H;values[side]=v;contact[side]=close
positions={s:H[contact[s]][::3,:3,3] for s,H in targets.items()}
shoulder={s:g[h.idx(s+'_Upperarm'),:3,3] for s in targets}
eye0=eye_camera(h,body,46)[:3,3]
table_height=float(np.quantile(mesh[-1,:,2],.02))
neutral=np.array([0.,.39,table_height+.47])-eye0
def reach_cost(shift):
    excess=np.concatenate([np.maximum(np.linalg.norm(v-shoulder[s]-shift,axis=1)-.475,0) for s,v in positions.items()])
    eye=eye0+shift
    return 3000*max(excess)**2+300*np.mean(excess**2)+np.sum((shift-neutral)**2)*.4+8*max(0,.37-(eye[2]-table_height))**2
h.world[:3,3]=minimize(reach_cost,neutral,method='Powell').x
eye=eye_camera(h,body,45)
points=mesh[::12,::10].reshape(-1,3)@canonical.T
aim=(points.min(0)+points.max(0))*.5
aim[0]=eye[0,3]
def unit(v):return v/max(np.linalg.norm(v),1e-10)
forward=unit(aim-eye[:3,3]);right=unit(np.cross(forward,[0,0,1]))
eye[:3,:3]=np.stack([right,np.cross(right,forward),-forward],axis=1)
coords=(points-eye[:3,3])@eye[:3,:3]
lens=np.clip(np.min([16.8,9.2]/np.max(abs(coords[:,:2]/coords[:,2:]),axis=0)),8,18)
anim=np.repeat(body[None],n,axis=0)
errors={}
for side,H in targets.items():
    arm=Arm(h,side,body,28)
    arm.pad_offsets=tip_local(h,side,values[side][n//4])[:2]
    reference,_=arm.solve(H[n//4])
    err=[]
    for i in range(n):
        p=realize(h,arm,reference,anim[i],H[i])
        anim[i]=fingers(h,side,values[side][i],p)
        if contact[side][i]:err.append(float(np.linalg.norm(h.fk(p)[h.idx(side+'_Hand'),:3,3]-H[i,:3,3])))
    errors[side]=[float(np.median(err)),float(np.max(err))] if err else []
table=pq.read_table(report['parquet'],columns=['timestamp','frame_index']).to_pydict()
w=h.world.copy();w[:3,:]=canonical.T@w[:3,:]
eye[:3,:]=canonical.T@eye[:3,:]
np.savez_compressed(dest/'worker.npz',local=anim.astype('f4'),world_transform=w,ego=eye,time=table['timestamp'],source_frame=table['frame_index'])
sha=lambda p:hashlib.file_digest(open(p,'rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(Path(p).read_bytes()).hexdigest()
report.update(contacts=anchors,reach_error_m=errors,ego_focal_mm=float(lens),fixed_eye=True,cloth_height_m=table_height,mesh_sha256=sha(report['asset']),worker_sha256=sha(dest/'worker.npz'))
(dest/'retarget.json').write_text(json.dumps(report,indent=2))
print(task,anchors,errors,lens,flush=True)
