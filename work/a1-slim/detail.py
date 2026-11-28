"""Frame the actual hand–object interaction from a second, fixed inspection camera."""
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parent;RUN=ROOT.parent;sys.path.insert(0,str(RUN/'a1-joint-replan/code'))
from joints import Rig,read,write
from contact import skin_points
from verify import windows
def run(k,version):
    base=(RUN/'a1-joint-replan/review/tasks'/k) if version=='held' else ROOT/version/'review/tasks'/k;dest=ROOT/version/'review/detail'/k;dest.mkdir(parents=True,exist_ok=True);meta=read(base/'input.json');d=np.load(meta['worker']);h=Rig(RUN);g=h.fk(d['local'],d['world_transform']);world=[];rays=[];wt=[]
    for ev in windows(read(RUN/'a1-recorded-camera/tasks'/k/'input.json')):
        s=ev['side'][0].upper();lo=ev.get('begin',ev.get('start',0));hi=ev.get('end',ev.get('end_exclusive',len(g)));ix=np.arange(lo,hi,3);tips=skin_points(RUN,s,g[ix]);world.extend(tips.reshape(-1,3));wr=g[ix,h.idx(s+'_Hand'),:3,3];fore=g[ix,h.idx(s+'_Forearm'),:3,3];v=fore-wr;v/=np.linalg.norm(v,axis=1,keepdims=True);rays.extend(v)
    cloud=np.array(world);center=(cloud.min(0)+cloud.max(0))*.5;rays=np.asarray(rays);view=np.load(base/'extrinsics.npz');src_eye=np.median(view['T_world_from_camera_cv'][:,:3,3],axis=0);src_dir=src_eye-center;src_dir/=np.linalg.norm(src_dir);dis=max(.65,np.linalg.norm(cloud.max(0)-cloud.min(0))+.25);best=None
    for az in range(0,360,15):
      for el in (24,35,46,58):
       a,z=np.deg2rad([az,el]);back=np.array([np.cos(a)*np.cos(z),np.sin(a)*np.cos(z),np.sin(z)]);right=np.cross([0,0,1],back);right/=np.linalg.norm(right);up=np.cross(back,right);R=np.stack([right,up,back],1);eye=center+dis*back;pc=(cloud-eye)@R;fx=min(1020,float(np.min(np.minimum(292*-pc[:,2]/(abs(pc[:,0])+.055),157*-pc[:,2]/(abs(pc[:,1])+.045)))));score=-np.maximum(rays@back-.15,0).mean()*.75+.16*(src_dir@back)+fx*.0002
       if best is None or score>best[0]:best=(score,R,eye,fx)
    _,R,eye,fx=best;M=np.eye(4);M[:3,:3]=R;M[:3,3]=eye;C=M@np.diag([1.,-1.,-1.,1.]);out=dict(view);N=len(g)
    for n,val in [('T_world_from_camera_cv',C),('T_camera_cv_from_world',np.linalg.inv(C)),('T_world_from_camera_usd',M)]:out[n]=np.repeat(val[None],N,axis=0)
    out['K_fx_fy_cx_cy']=np.tile([fx,fx,320.,180.],(N,1));np.savez_compressed(dest/'extrinsics.npz',**out);meta.update(full_body=True,K=[fx,fx,320.,180.],review_camera='supplemental fixed interaction view');write(dest/'input.json',meta)
if __name__=='__main__':run(*sys.argv[1:3])
