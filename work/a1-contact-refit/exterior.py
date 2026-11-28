"""Fit a donor grasp with pad-to-surface residuals and native digit rotations in the object frame."""
from pathlib import Path
import sys
from auditgeom import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arms import turn
from polish import read,sha,dynamics,sets
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
import shutil
base=run/'a1-grasp-audit-1126';first=run/'a1-contact-refit';v2=run/'a1-contact-refit-v2'
def patch_hand(tree,inv,sk,local,g,wr,s,side):
    digits=[[names.index(s+'_'+d+str(i)) for i in [1,2,3]] for d in ('Thumb','Index','Mid','Ring','Pinky')]
    selected=np.unique(np.r_[np.arange(0,len(sk.coeff),2),np.concatenate([a[::2] for a in sk.tip])])
    pads=[np.flatnonzero(np.isin(selected,a)) for a in sk.tip]
    def positions(q,full=False):
        posed=g.copy();rots=[]
        for j,chain in enumerate(digits):
            axis=np.array([1,0,0]) if j==0 else np.array([0,0,1])
            rot0=R.from_rotvec(q[6+j*2]*axis).as_matrix()
            rot1=R.from_rotvec(q[7+j*2]*axis).as_matrix()
            rs=[]
            for b,t in zip(chain,[rot0,rot1,rot1]):
                l=local[b].copy();l[:3,:3]=l[:3,:3]@t;posed[b]=posed[prior['parents'][b]]@l;rs.append(l[:3,:3])
            rots.extend(rs)
        delta=R.from_rotvec(q[3:6]).as_matrix()
        P=sk.points(posed)*.001;P=(P-g[wr,:3,3])@delta.T+g[wr,:3,3]+q[:3]*.001
        if full:return P,np.array(rots),delta
        return P[selected]@inv[:3,:3].T+inv[:3,3]
    def cost(q):
        P=positions(q);sd=tree.compute_signed_distance(tensor(P),nthreads=1,nsamples=3).numpy().astype(float)*1000
        # Fixed-length residuals keep finite differences valid when nearest patches switch.
        pen=np.minimum(sd-.20,0);tip=[np.sort(abs(sd[idx]))[:5].mean() for idx in pads]
        return np.r_[pen*.45,6*np.sort(pen)[:8],2*np.array(tip)[:3],.035*q[:3],q[3:]*1.8]
    bounds=np.r_[[40]*3,[.48]*3,[.48]*10]
    best=None
    for initial in [np.zeros(16),np.r_[side*7,[0]*13],np.r_[side*17,[0]*13]]:
        def jac(q):
            f=cost(q);ds=np.r_[[.14]*3,[.007]*13];return np.stack([(cost(q+np.eye(16)[j]*ds[j])-f)/ds[j] for j in range(16)],1)
        fit=least_squares(cost,initial,jac=jac,bounds=(-bounds,bounds),max_nfev=28,ftol=.0006,xtol=.0006)
        if best is None or fit.cost<best.cost:best=fit
    q=best.x;v,rots,delta=positions(q,True);w=g[wr].copy();w[:3,3]+=q[:3]*.001;w[:3,:3]=delta@w[:3,:3]
    return best.cost,w,rots,q
def reach(x,g,side,W,Wr):
    sh,el,wr=[names.index(side+'_'+n) for n in ['Upperarm','Forearm','Hand']]
    S,E,O=[g[:,j,:3,3] for j in [sh,el,wr]];a=unit(O-S);b=unit(W-S);D=np.linalg.norm(W-S,axis=1)
    l1=np.linalg.norm(E-S,axis=1);l2=np.linalg.norm(O-E,axis=1);d=np.clip(D,abs(l1-l2)+.00001,l1+l2-.00001);Wt=S+b*d[:,None]
    v=unit(E-S-a*((E-S)*a).sum(1,keepdims=True));v=(turn(a,b)@v[...,None])[...,0]
    t=(l1*l1+d*d-l2*l2)/(2*d);E2=S+b*t[:,None]+v*np.sqrt(np.maximum(0,l1*l1-t*t))[:,None]
    def frame(i,j):
        u=unit(i);n=unit(np.cross(i,j));return np.stack((u,n,np.cross(u,n)),-1)
    Q=frame(E2-S,Wt-E2)@frame(E-S,O-E).swapaxes(-1,-2)
    U=Q@g[:,sh,:3,:3];F=turn((Q@(O-E)[...,None])[...,0],Wt-E2)@Q@g[:,el,:3,:3]
    x[:,sh,:3,:3]=g[:,prior['parents'][sh],:3,:3].swapaxes(-1,-2)@U;x[:,el,:3,:3]=U.swapaxes(-1,-2)@F;x[:,wr,:3,:3]=F.swapaxes(-1,-2)@Wr
def fit(row):
    k=row['key'];v=row['recorded_view'];meta=row['config']['views'][v]['input'];cfg=read(first/'smooth'/k/'config.json');src=dict(np.load(meta['worker']));old=src['local'];startp=v2/'smooth'/k/'worker.npz'
    local=np.load(startp)['local'].copy() if startp.exists() else old.copy();g=fk(local,prior['parents'],src['world_transform']);geo=Geometry(run,dict(meta,key=k))
    rec=[];events=row['config']['interaction_windows'];tim=read(base/'onsets'/(k+'.json'));evs=read(base/'result'/(k+'.json'))['events']
    for side in 'LR':
        wr=names.index(side+'_Hand');tg=g[:,wr].copy();sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side);dirty=False
        for j,e in enumerate(events):
            if e['side'][0].upper()!=side or 'vertex' in e or (k=='heat_the_food_in_the_microwave' and e.get('link')!='food'):continue
            if not evs[j]['penetr']:continue
            tree,inv=surface(geo,e)
            if tree is None:continue
            b,end=evs[j]['b'],evs[j]['end'];T=np.linalg.inv(inv);donor=(b+end)//2
            start=tim[j]['early'][0][0]-4 if tim[j].get('early') else b
            best=None
            for donor in np.unique(np.linspace(b+3,end-4,3).astype(int)):
                val,w,rots,q=patch_hand(tree,inv[donor],sk,local[donor],g[donor],wr,side,unit(g[max(0,b-18),wr,:3,3]-g[b,wr,:3,3]))
                if best is None or val<best[0]:best=(val,int(donor),w,rots,q)
            val,donor,w,rots,q=best;rel=inv[donor]@w
            ids=[names.index(side+'_'+d+str(i)) for d in ('Thumb','Index','Mid','Ring','Pinky') for i in [1,2,3]]
            for f in range(max(0,start-26),min(len(g),end+23)):
                t=np.clip((f-start+26)/26,0,1)*np.clip((end+23-f)/23,0,1);t=t*t*(3-2*t)
                a=local[f,ids,:3,:3];local[f,ids,:3,:3]=a@R.from_rotvec(t*R.from_matrix(a.swapaxes(-1,-2)@rots).as_rotvec()).as_matrix()
                target=T[f]@rel;tg[f,:3,3]=g[f,wr,:3,3]*(1-t)+t*target[:3,3];a=g[f,wr,:3,:3];tg[f,:3,:3]=a@R.from_rotvec(t*R.from_matrix(a.T@target[:3,:3]).as_rotvec()).as_matrix()
            rec.append(dict(side=side,target=evs[j]['obj'],donor=donor,engage=start,solution=q.tolist(),residual=float(val)));dirty=True
        if dirty:reach(local,g,side,tg[:,:3,3],tg[:,:3,:3])
    dest=root/'smooth'/k;dest.mkdir(parents=True,exist_ok=True);src['local']=local;np.savez_compressed(dest/'worker.npz',**src)
    cfg['motion']['sha256']=sha(dest/'worker.npz');cfg['refit']={'baseline_sha256':sha(meta['worker']),'baseline_worker':meta['worker'],'contact_fit':rec,'parent_worker':str(startp) if startp.exists() else meta['worker'],'solver_sha256':{n:sha(root/n) for n in ('exterior.py','arms.py','auditgeom.py')},'polish':{'before':dynamics(old),'after':dynamics(local)}}
    for view in (v,'front'):
        d=dest/view;d.mkdir(exist_ok=True);info=cfg['views'][view];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=cfg['motion']['sha256']);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(first/'smooth'/k/view/'extrinsics.npz',d/'extrinsics.npz')
    (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print('SOLVED',k,flush=True)
for r in rows:
 if r['key'] in read(root/'keys.json'):
    try:fit(r)
    except Exception:traceback.print_exc()
