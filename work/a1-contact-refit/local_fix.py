"""Use event-local surface constraints, smooth transitions and the original support at unrelated frames."""
import json,sys,shutil
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull
from polish import read,sha,dynamics,sets
from arms import unit,turn
root=Path(__file__).resolve().parent;run=root.parent;base=run/'a1-grasp-audit-1126';first=run/'a1-contact-refit';second=run/'a1-contact-refit-v2'
sys.path.insert(0,str(run/'a1-slender-grip'));from audit import Skin,fk
h=np.load(run/'human41/output/worker-mocap-prior.npz');names=[n.split('/')[-1] for n in h['names']]
def smoothrot(a,sigma):
    q=R.from_matrix(a.reshape(-1,3,3)).as_quat().reshape(a.shape[:-2]+(4,));q[1:]*=np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1).cumprod(0)[...,None]
    return R.from_quat(gaussian_filter1d(q,sigma,axis=0,mode='nearest').reshape(-1,4)).as_matrix().reshape(a.shape)
def blend(a,b,w):
    shape=a.shape;v=R.from_matrix((a.swapaxes(-1,-2)@b).reshape(-1,3,3)).as_rotvec().reshape(len(a),-1,3)
    return a@R.from_rotvec((w[:,None,None]*v).reshape(-1,3)).as_matrix().reshape(shape)
def fit(r):
    k=r['key'];view=r['recorded_view'];cfg=read(first/'smooth'/k/'config.json');src=dict(np.load(cfg['refit']['baseline_worker']));old=src['local'].copy();x=old.copy();g=fk(old,h['parents'],src['world_transform']);N=len(g)
    table=read(base/'tablemesh'/(k+'.json'));corn=read(run/'a1-camera-release/tables.json')[k].get('corners');evs=read(base/'result'/(k+'.json'))['events']
    special=k=='heat_the_food_in_the_microwave';other=second/'smooth'/k/'worker.npz';polishmat=np.load(other)['local'] if other.exists() else np.load(first/'smooth'/k/'worker.npz')['local'];pars={}
    for side in 'LR':
        ids=[j for j in sets['arm']+sets['digits'] if names[j].startswith(side+'_')];sh,el,wr=[names.index(side+'_'+s) for s in ['Upperarm','Forearm','Hand']]
        weights=np.zeros(N);kind=''
        if special:
            if side=='R':
                polishmat=np.load(run/'a1-contact-refit-v5/smooth'/k/'worker.npz')['local']
                weights=np.clip((204-np.arange(N))/18,0,1);weights*=weights*(3-2*weights);kind='early contact and exterior food fit'
            else:weights[:]=1;kind='push'
        else:
            # Small corrections are useful only inside the source episode's measured failure windows.
            for e in evs:
                if e['side']==side:
                    for a,b in e['penetr']+e['elbow']:
                        weights[max(0,a-2):min(N,b+3)]=.35
            weights=gaussian_filter1d(weights,3,mode='nearest');kind='localized'
        x[:,ids,:3,:3]=blend(old[:,ids,:3,:3],polishmat[:,ids,:3,:3],weights)
        # Dampen the actual joint trajectory more in rapid transitions.
        diff=np.linalg.norm(R.from_matrix((x[1:,ids,:3,:3]@x[:-1,ids,:3,:3].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(N-1,len(ids),3),axis=-1).max(1)*180/np.pi
        gain=gaussian_filter1d(maximum_filter1d(np.r_[0,diff],5),1).clip(0,12)/12
        a=x[:,ids,:3,:3].copy();x[:,ids,:3,:3]=blend(a,smoothrot(a,2.6 if special else 1.35),gain*.85)
        spans=table.get(side,[]);delta=np.zeros((N,3))
        if spans and corn:
            sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),h,side);eq=ConvexHull(np.array(corn)[:,:2]).equations;plane=np.r_[[[0,0,1]],np.c_[eq[:,:2],np.zeros(len(eq))]];intercept=np.r_[-np.median(np.array(corn)[:,2]),eq[:,2]]
            gg=fk(x,h['parents'],src['world_transform']);eligible=np.zeros(N,bool)
            for a,b in spans:eligible[max(0,a-13):min(N,b+14)]=True
            for f in np.where(eligible)[0]:
                p=sk.points(gg[f])*.001;minima=(p@plane.T+intercept).min(0);j=minima.argmax()
                delta[f]=plane[j]*max(0,.002-minima[j])
            delta=gaussian_filter1d(delta,2.5,axis=0,mode='nearest');length=np.linalg.norm(delta,axis=1);delta*=np.minimum(1,.080/(length+1e-9))[:,None]
            # Rotate from the existing triangle plane to the new shoulder–elbow–wrist triangle.
            P,E,W=[gg[:,j,:3,3] for j in (sh,el,wr)];target=W+delta;l1=np.linalg.norm(E-P,axis=1);l2=np.linalg.norm(W-E,axis=1);a=unit(W-P);b=unit(target-P);D=np.clip(np.linalg.norm(target-P,axis=1),abs(l1-l2)+1e-5,l1+l2-1e-5)
            t=(l1*l1+D*D-l2*l2)/(2*D);p=unit(E-P-a*((E-P)*a).sum(1,keepdims=True));p=(turn(a,b)@p[...,None])[...,0];ep=P+b*t[:,None]+p*np.sqrt(np.maximum(0,l1*l1-t*t))[:,None]
            Q=turn(E-P,ep-P);U=Q@gg[:,sh,:3,:3];F=turn((Q@(W-E)[...,None])[...,0],P+b*D[:,None]-ep)@Q@gg[:,el,:3,:3];mask=length>1e-6
            for j,mat in [(sh,gg[:,h['parents'][sh],:3,:3].swapaxes(-1,-2)@U),(el,U.swapaxes(-1,-2)@F),(wr,F.swapaxes(-1,-2)@gg[:,wr,:3,:3])]:x[mask,j,:3,:3]=mat[mask]
        pars[side]={'mode':kind,'table_spans':spans,'max_displacement_m':float(np.linalg.norm(delta,axis=1).max())}
    dest=root/'smooth'/k;dest.mkdir(parents=True,exist_ok=True);src['local']=x;np.savez_compressed(dest/'worker.npz',**src);cfg['motion']['sha256']=sha(dest/'worker.npz')
    cfg['refit']={'baseline_sha256':sha(r['config']['views'][view]['input']['worker']),'baseline_worker':r['config']['views'][view]['input']['worker'],'pass6':pars,'solver_sha256':sha(__file__),'polish':{'before':dynamics(old),'after':dynamics(x)}}
    for v in (view,'front'):
        d=dest/v;d.mkdir(exist_ok=True);info=cfg['views'][v];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=cfg['motion']['sha256']);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(first/'smooth'/k/v/'extrinsics.npz',d/'extrinsics.npz')
    (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False))
for r in read(base/'batch.json'):
 if r['key'] in read(root/'keys.json'):fit(r)
