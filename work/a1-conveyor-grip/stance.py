"""Reposition the Worker to clear the recorded optical axis, keeping the solved hand pose."""
from geometry import *
from transport import frame,sha
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot
import json,shutil
def run(R=None,C=None):
    R=R or Path.home()/'Documents/Codex/artifacts';C=C or R/'a1-conveyor-grip';key='pick_the_package_on_conveyor'
    src=C/'final'/key;dest=C/'aligned'/key;dest.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((src/'config.json').read_text());data=dict(np.load(src/'worker.npz'));lt=data['local'];h=np.load(R/'a1-renderpeople-sample/prior.npz');parent=h['parents'];g=fk(lt,parent,data['world_transform']);names=[n.split('/')[-1] for n in h['names']]
    sh,el,wr=[names.index('L_'+n) for n in ('Upperarm','Forearm','Hand')]
    T=np.load(src/'tasks/extrinsics.npz')['T_world_from_camera_cv']
    A=np.deg2rad(np.arange(-125,126,6));B=np.deg2rad(np.arange(-80,81,8));rest=h['rest'];bone=unit(rest[wr,:3,3]);tw=Rot.from_rotvec(B[:,None]*bone).as_matrix()
    def generate(f,shift,angle,roll,grid):
        S,E,W=[g[f,j,:3,3].astype(float) for j in (sh,el,wr)];cam=T[f,:3,3];t=np.clip((f-280)/44,0,1);S+=shift*(t*t*(3-2*t))
        # Hand outside the action keeps the original body-relative rest.
        blend=np.clip((f-265)/45,0,1);blend=blend*blend*(3-2*blend);W+=0
        d=W-S;dist=np.linalg.norm(d);d=unit(d);a,b=lt[f,[el,wr],:3,3];l1,l2=np.linalg.norm(a),np.linalg.norm(b);reach=np.clip(dist,abs(l1-l2)+1e-6,l1+l2-.0002)
        along=(l1*l1-l2*l2+reach*reach)/(2*reach);rad=np.sqrt(max(0,l1*l1-along*along))
        pref=np.array([-.9,-.32,-.9]);pole=unit(pref-d*(pref@d))
        v=np.cos(angle)[:,None]*pole+np.sin(angle)[:,None]*np.cross(d,pole);arm=d*along+v*rad;fore=d*reach-arm
        r=unit(a)@rest[el,:3,:3];end=unit(b);j=r[1]*end[1]+r[2]*end[2];k=-r[1]*end[2]+r[2]*end[1]
        hinge=np.arctan2(k,j)+np.arccos(np.clip(((reach**2-l1*l1-l2*l2)/(2*l1*l2)-r[0]*end[0])/np.hypot(j,k),-1,1))
        elm=rest[el,:3,:3]@Rot.from_rotvec([hinge,0,0]).as_matrix();localframe=frame(a,elm@b)
        upper=frame(arm,fore)@localframe.T;elbow=elm@(tw if grid else Rot.from_rotvec(roll[:,None]*bone).as_matrix())
        wrist=np.swapaxes(upper[:,None]@elbow[None],-1,-2)@g[f,wr,:3,:3];e=S+arm
        if not grid:return g[f,parent[sh],:3,:3].T@upper[0],elbow[0],wrist[0,0]
        q=Rot.from_matrix((rest[wr,:3,:3].T@wrist).reshape(-1,3,3)).as_euler('YXZ',degrees=True).reshape(len(A),len(B),3)
        excess=(abs(q)-[94,24,49]).clip(0);orient=.014*(q*q).sum(-1)+.014*np.rad2deg(B)**2+9*(excess**2).sum(-1)
        best=orient.argmin(1);axis=unit(W-cam);ds=[]
        for a,b,cap in [(S,e,1),(e,W,.66)]:
            t=np.linspace(0,cap,8)[:,None,None];dxyz=(1-t)*a+t*b-cam
            ds.append(np.linalg.norm(dxyz-np.clip(dxyz@axis,0,np.linalg.norm(W-cam))[:,:,None]*axis,axis=-1).min(0))
        gap=np.minimum(*ds)
        cost=orient[np.arange(len(A)),best]+.01*np.rad2deg(angle)**2+2.0e5*np.maximum(0,.13-gap)**2+1.e4*np.maximum(0,e[:,0]-S[0]+.04)**2 + 1.e4*np.maximum(0,e[:,2]-S[2]+.06)**2+2.e7*(dist-reach)**2
        return cost,best
    options=[]
    for x in [-.16,-.10,-.04,.02]:
        for y in [.04,.10,.16]:
            for z in [-.16,-.10,-.04]:
                shift=np.array([x,y,z]);cost=np.array([generate(f,shift,A,B,True)[0].min() for f in range(309,462,8)])
                # Keep the pelvis and its passive arm behind the conveyor.
                options.append((np.percentile(cost,92)+.5*cost.mean()+1600*shift@shift,shift))
    _,shift=min(options,key=lambda a:a[0]);print('shift',shift,flush=True);start=215;loss=[];rolls=[]
    for f in range(start,len(lt)):
        cs,rs=generate(f,shift,A,B,True);loss.append(cs);rolls.append(rs)
    tr=.29*np.rad2deg(A[:,None]-A[None,:])**2
    prev=loss[0];path=[]
    for c in loss[1:]:
        m=prev[:,None]+tr;idx=m.argmin(0);prev=m[idx,np.arange(len(A))]+c;path.append(idx)
    states=[prev.argmin()]
    for idx in path[::-1]:states.append(idx[states[-1]])
    states=states[::-1];a=gaussian_filter1d(A[states],2,mode='nearest');b=gaussian_filter1d(B[np.array(rolls)[np.arange(len(states)),states]],2,mode='nearest')
    from transport import mix
    for i,f in enumerate(range(start,len(lt))):
        mats=np.array(generate(f,shift,a[i:i+1],b[i:i+1],False));blend=np.clip(i/30,0,1);blend=blend*blend*(3-2*blend)
        lt[f,[sh,el,wr],:3,:3]=mix(lt[f,[sh,el,wr],:3,:3],mats,blend)
    idx=np.flatnonzero(parent<0);t=np.clip((np.arange(len(lt))-280)/44,0,1);displacement=(t*t*(3-2*t))[:,None]*shift
    lt[...,:3,3][:,idx]+=(displacement@np.linalg.inv(data['world_transform'][:3,:3]).T)[:,None,:]
    ng=fk(lt,parent,data['world_transform']);cfg['stance_adjustment']={'pelvis_translation_m':shift.tolist(),'transition_frames':[280,324],'root_indices':idx.tolist(),'solver_sha256':sha(Path(__file__)),'max_hold_wrist_position_error_mm':float(1000*np.linalg.norm(ng[356:,wr,:3,3]-g[356:,wr,:3,3],axis=-1).max()),'visible_elbow_pole':'outward and down','swivel_deg':np.rad2deg(a).tolist(),'pronation_deg':np.rad2deg(b).tolist()}
    np.savez_compressed(dest/'worker.npz',**data);cfg['worker_sha256']=sha(dest/'worker.npz');(dest/'config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    for v in ('tasks','front'):
        d=dest/v;d.mkdir(exist_ok=True);sub=src/v;m=json.loads((sub/'input.json').read_text());m['worker']=m['worker'].replace('/final/','/aligned/');m['worker_sha256']=cfg['worker_sha256']
        if v=='tasks':m['ego_mesh']='forearms'
        (d/'input.json').write_text(json.dumps(m));shutil.copy2(sub/'extrinsics.npz',d/'extrinsics.npz')
    print('max reach error',cfg['stance_adjustment']['max_hold_wrist_position_error_mm'])
if __name__=='__main__':run()
