"""Repair short gaps from neighbouring verified object-relative grasps with bounded full-arm IK."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from audit import Skin,fk,field_data,hits,audit
from transport import mix,sha
from scipy.ndimage import minimum_filter1d
def native_mats(q,rest):
    n=len(q);m=np.empty((4,3,3))
    m[0]=Rot.from_euler('XZY',[q[0],q[1],0]).as_matrix()
    m[1]=Rot.from_rotvec(q[2:5]).as_matrix()
    m[2]=Rot.from_rotvec([q[5],0,0]).as_matrix()
    m[3]=Rot.from_euler('YXZ',q[6:]).as_matrix()
    return rest@m
def native_params(local,rest):
    r=rest.transpose(0,2,1)@local
    return np.r_[Rot.from_matrix(r[0]).as_euler('XZY')[:2],Rot.from_matrix(r[1]).as_rotvec(),
                 Rot.from_matrix(r[2]).as_euler('XYZ')[0],Rot.from_matrix(r[3]).as_euler('YXZ')]
def valid_measure(v,sk,T,sd,width):
    xyz=(v-T[:3,3]*1000)@T[:3,:3];dist=sd(xyz)
    near=[xyz[ids][abs(dist[ids])<1.55] for ids in sk.tip[:3]]
    def opposite(a,b):
        if not len(a) or not len(b):return False
        na,nb=[np.stack([sd(x+y)-sd(x-y) for y in np.eye(3)*.7],1) for x in (a,b)]
        na/=np.linalg.norm(na,axis=1)[:,None].clip(.0001);nb/=np.linalg.norm(nb,axis=1)[:,None].clip(.0001)
        dr=b[None]-a[:,None];w=np.linalg.norm(dr,axis=-1);dr/=w[:,:,None].clip(.01)
        return bool(((na@nb.T<-.45)&((na[:,None]*dr).sum(2)<-.25)&((nb[None]*dr).sum(2)>.25)&(w>2.3)&(w<width-1)).any())
    return (dist.min()>-1.35 and any(opposite(near[0],s) for s in near[1:]) and not hits(v[sk.faces[1]],v[sk.faces[2]]))
def correct(z,row,sk,h,field):
    g=fk(z['local'],h['parents'],z['world_transform']);local=z['local']
    b,e=row['start'],row['stop'];s=row['side'];T,sd=field_data(field)
    fi=np.arange(b,e);arm=[sk.names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]
    fingers=[sk.names.index(s+'_'+n+str(i)) for n in ('Thumb','Index','Mid','Ring','Pinky') for i in (1,2,3)]
    width=min(75,max(42,1.25*row['pca_extent_mm'][1]))
    good=np.array([valid_measure(sk.points(g[f]),sk,T[f],sd,width) for f in fi])
    source=local.copy();wristrel=np.linalg.inv(T)@g[:,arm[-1]]
    # Isolated single-frame contacts near penetration are unreliable as exemplar poses.
    anchors=fi[minimum_filter1d(good.astype(int),3).astype(bool)]
    if not len(anchors):anchors=fi[good]
    if not len(anchors):return dict(valid_before=0,solved=0)
    rest=h['rest'][arm,:3,:3];torso=h['parents'][arm[0]]
    lo=np.array([-.15,-.4,-2.7,-2.7,-2.7,.10,-1.65,-.40,-.85]);hi=np.array([.65,.4,2.7,2.7,2.7,2.45,1.65,.40,.85])
    prev=None;solved=0
    for f in fi[~good]:
        j=np.searchsorted(anchors,f);a=anchors[max(0,j-1)];c=anchors[min(j,len(anchors)-1)]
        # Interpolate in the target frame so that recorded object motion is preserved.
        t=np.clip((f-a)/max(1,c-a),0,1);t=t*t*(3-2*t)
        desired=wristrel[a].copy();desired[:3,3]=(1-t)*wristrel[a,:3,3]+t*wristrel[c,:3,3]
        desired[:3,:3]=mix(wristrel[a,:3,:3],wristrel[c,:3,:3],t)
        target=np.linalg.inv(g[f,torso])@T[f]@desired
        base=source[f,arm].astype(float)
        q0=native_params(base[:,:3,:3],rest).clip(lo+1e-7,hi-1e-7)
        rawr=base[:,:3,:3]@native_mats(q0,rest).transpose(0,2,1)
        def mats(q):return rawr@native_mats(q,rest)
        def residual(q):
            r=mats(q);p=base[0,:3,3].copy();r0=r[0]
            for i in (1,2,3):p+=r0@base[i,:3,3];r0=r0@r[i]
            return np.r_[(p-target[:3,3])*1000,Rot.from_matrix(r0.T@target[:3,:3]).as_rotvec()*95,(q-q0)*[5,5,2,2,2,2,1.4,1.4,1.4]]
        q=least_squares(residual,q0,bounds=(lo,hi),max_nfev=32,ftol=1e-5).x
        local[f,arm,:3,:3]=mats(q)
        local[f,fingers,:3,:3]=mix(source[a,fingers,:3,:3],source[c,fingers,:3,:3],t)
        solved+=1
    return dict(valid_before=int(good.sum()),samples=len(fi),solved=solved)
def run(root,k,selected):
    cache=root/'a1-slender-grip';folder=cache/selected/k;h=np.load(root/'a1-renderpeople-sample/prior.npz')
    cfg=json.loads((folder/'config.json').read_text());z=dict(np.load(folder/'worker.npz'))
    for ev in cfg['events']:
        row=ev['source'];s=row['side'];sk=Skin(cache/f'a1-slender-grip/skin-{s}.npz',h,s);field=cache/'a1-hoi-quality'/k/'objects'/row['object']/'field.npz'
        ev['gap_repair']=correct(z,row,sk,h,field)
        ev['after']=audit(fk(z['local'],h['parents'],z['world_transform']),sk,field,row['start'],row['stop'],1)
        print(k,s,ev['gap_repair'],ev['after'],flush=True)
    out=cache/'closed'/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**z)
    cfg.update(worker=sha(out/'worker.npz'),gap_solver_sha256=sha(Path(__file__)),base_solver=selected)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
    root=Path.home()/'Documents/Codex/artifacts'
    for arg in sys.argv[1:]:
        method,k=arg.split('/');run(root,k,method)
