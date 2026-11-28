"""Choose an outward left elbow with a continuous swivel while preserving the world wrist transform."""
from geometry import *
from transport import sha
import json,shutil
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot
def run():
    R=Path.home()/'Documents/Codex/artifacts';C=R/'a1-conveyor-grip';key='pick_the_package_on_conveyor'
    src=C/'final'/key;dest=C/'elbow'/key;dest.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((src/'config.json').read_text());data=dict(np.load(src/'worker.npz'));lt=data['local'];h=np.load(R/'a1-renderpeople-sample/prior.npz');parent=h['parents'];g=fk(lt,parent,data['world_transform']);names=[n.split('/')[-1] for n in h['names']]
    sh,el,wr=[names.index('L_'+n) for n in ('Upperarm','Forearm','Hand')]
    T=np.load(src/'tasks/extrinsics.npz')['T_world_from_camera_cv'];A=np.deg2rad(np.arange(-183,185,3.5));B=np.deg2rad(np.arange(-150,151,3));na,nb=len(A),len(B)
    bone=unit(h['rest'][wr,:3,3]);twist=Rot.from_rotvec(B[:,None]*bone).as_matrix();start=260
    costs=[];rolls=[]
    def variants(f):
        s,e,w=[g[f,j,:3,3] for j in (sh,el,wr)];ax=unit(w-s);rot=Rot.from_rotvec(A[:,None]*ax).as_matrix();new_e=s+(rot@(e-s)).reshape(-1,3)
        rs=g[f,parent[sh],:3,:3].T@rot@g[f,sh,:3,:3]
        re=lt[f,el,:3,:3]@twist
        rw=np.swapaxes(rot[:,None]@g[f,el,:3,:3]@twist[None],-1,-2)@g[f,wr,:3,:3]
        return s,new_e,w,rs,re,rw
    for f in range(start,len(lt)):
        s,e,w,rs,re,rw=variants(f)
        phys=Rot.from_matrix((h['rest'][wr,:3,:3].T@rw).reshape(-1,3,3)).as_euler('YXZ',degrees=True).reshape(na,nb,3)
        excess=np.maximum(0,abs(phys)-[90,26,54]);elrv=Rot.from_matrix(h['rest'][el,:3,:3].T@re).as_rotvec();rolltotal=np.abs(elrv@bone)*57.3
        posture=(150*np.square(excess).sum(-1)+8*np.maximum(0,rolltotal-76)**2+.012*(phys**2).sum(-1)+.012*np.rad2deg(B)**2)
        j=posture.argmin(1);rolls.append(j);cost=posture[np.arange(na),j]
        # Soft natural outward/downward elbow pole and clearance from the original optical ray.
        eye=T[f,:3,3];delta=w-eye;delta=unit(delta)
        rays=[]
        for a,b in [(s,e),(e,w)]:
            t=np.linspace(.0,.82,8)[:,None,None];pts=(1-t)*a+t*b;d=pts-eye;dist=np.linalg.norm(d-np.clip(d@delta,0,np.linalg.norm(w-eye)*.8)[...,None]*delta,axis=-1);rays.append(dist.min(0))
        ray=np.minimum(*rays);cost+=45000*np.maximum(0,.15-ray)**2
        cost+=18000*np.maximum(0,e[:,0]-s[0]+.045)**2+15000*np.maximum(0,e[:,2]-s[2]+.095)**2 + .003*np.rad2deg(A)**2
        costs.append(cost)
        if f in (350,370,403):
            for i in range(0,na,6):
                print(f,int(np.rad2deg(A[i])),np.round(e[i],2),round(ray[i],2),np.round(phys[i,j[i]]),int(posture[i,j[i]]),int(cost[i]),flush=True)
    trans=.18*(np.rad2deg(A[:,None]-A[None,:]))**2
    prev=costs[0]+.9*np.rad2deg(A)**2;path=[]
    for loss in costs[1:]:
        m=prev[:,None]+trans;k=m.argmin(0);prev=m[k,np.arange(na)]+loss;path.append(k)
    states=[int(prev.argmin())]
    for k in path[::-1]:states.append(int(k[states[-1]]))
    states=np.array(states[::-1]);angles=gaussian_filter1d(A[states],2.5,mode='nearest');rr=gaussian_filter1d(B[np.array(rolls)[np.arange(len(states)),states]],2.5,mode='nearest')
    gain=np.clip(np.arange(len(states))/22,0,1);gain*=gain*(3-2*gain);angles*=gain;rr*=gain
    old=lt.copy()
    for i,f in enumerate(range(start,len(lt))):
        s,e,w=[g[f,j,:3,3] for j in (sh,el,wr)];rot=Rot.from_rotvec(angles[i]*unit(w-s)).as_matrix();r=Rot.from_rotvec(rr[i]*bone).as_matrix()
        lt[f,sh,:3,:3]=g[f,parent[sh],:3,:3].T@rot@g[f,sh,:3,:3]
        lt[f,el,:3,:3]=old[f,el,:3,:3]@r;lt[f,wr,:3,:3]=(rot@g[f,el,:3,:3]@r).T@g[f,wr,:3,:3]
    ng=fk(lt,parent,data['world_transform']);err=np.abs(ng[:,wr]-g[:,wr]).max();assert err<3e-5,err
    cfg['elbow_refit']={'solver_sha256':sha(Path(__file__)),'swivel_deg':np.round(np.rad2deg(angles),5).tolist(),'pronation_delta_deg':np.round(np.rad2deg(rr),5).tolist(),'first_frame':start,'max_world_wrist_matrix_error':float(err)}
    np.savez_compressed(dest/'worker.npz',**data);cfg['worker_sha256']=sha(dest/'worker.npz');(dest/'config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    for v in ('tasks','front'):
        d=dest/v;d.mkdir(exist_ok=True);sub=src/v;m=json.loads((sub/'input.json').read_text());m['worker']=m['worker'].replace('/final/','/elbow/');m['worker_sha256']=cfg['worker_sha256']
        if v=='tasks':m.pop('ego_mesh',None)
        (d/'input.json').write_text(json.dumps(m));shutil.copy2(sub/'extrinsics.npz',d/'extrinsics.npz')
    for f in (350,370,403):print(f,g[f,el,:3,3],ng[f,el,:3,3])
if __name__=='__main__':run()
