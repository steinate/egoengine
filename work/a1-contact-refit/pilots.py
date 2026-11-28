"""Fit transport in object coordinates and select a collision-screened standing position for the parcel."""
import sys,json,shutil,hashlib
from pathlib import Path
from auditgeom import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arms import apply_ik
from swivel import resolve
from polish import dynamics
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize
first=run/'a1-contact-refit';base=run/'a1-grasp-audit-1126'
def ease(u):
    t=np.clip(u,0,1);return t*t*(3-2*t)
def mix(a,b,w):
    return a@R.from_rotvec(w*R.from_matrix(a.swapaxes(-1,-2)@b).as_rotvec()).as_matrix()
def fixed_contact(tree,p,skin,push):
    """Minimize collision over the entire hand and retain patches on different digits."""
    ids=np.unique(np.r_[np.arange(0,len(p),3),np.concatenate([a[::3] for a in skin.tip])])
    pads=[np.flatnonzero(np.isin(ids,tip)) for tip in skin.tip]
    def calc(v):
        sd=tree.compute_signed_distance(tensor(p[ids]+v*.001),nthreads=1,nsamples=3).numpy()*1000
        near=np.array([np.min(abs(sd[t])) for t in pads]);opp=(np.sort(near[1:])[0]+near[0]) if not push else np.sort(near)[1]
        dep=np.maximum(-sd-.7,0)
        return 7*dep.max()**2+.9*np.mean(dep**2)+1.6*opp**2+.018*(v@v)
    best=np.zeros(3);score=calc(best)
    for step in [10,5,2,1]:
        for _ in range(3):
            moves=np.array([np.zeros(3),*[np.eye(3)[j]*z*step for j in range(3) for z in (-1,1)]])
            options=[(calc(best+v),ii) for ii,v in enumerate(moves) if np.linalg.norm(best+v)<36]
            value,ii=min(options)
            if ii==0:break
            score=value;best+=moves[ii]
    return score,best*.001
def package(row,cfg,data):
    k=row['key'];old=data['local'];world=data['world_transform'];g=fk(old,prior['parents'],world);s='L';wr=names.index('L_Hand')
    cam=np.load(run/'a1-camera-release/published'/k/row['recorded_view']/'extrinsics.npz')['T_world_from_camera_cv'][:,:3,3]
    shape=np.load(run/'a1-body-contact/shape.npz');samples=np.unique(np.r_[np.arange(0,len(g),4),len(g)-1]).astype(int)
    from scipy import sparse
    jacket=sparse.load_npz(run/'a1-body-contact/Lforearm.npz')[::7];chest=names.index('Spine02');ids=np.array([names.index('L_'+n) for n in ('Upperarm','Forearm','Hand')]);norms=np.array([np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)])
    def candidate(shift,frames):
        x=old[frames].copy();original=g[frames];t=ease((frames-210)/66)
        x[:,0,:3,3]+=(t[:,None]*shift)@np.linalg.inv(world[:3,:3]).T
        gg=fk(x,prior['parents'],world);apply_ik(x,gg,s,names,prior['parents'],original[:,wr,:3,3],original[:,wr,:3,:3],np.ones(len(x)))
        gg=fk(x,prior['parents'],world);a,b=resolve(x,gg,prior,s,shape,cam[frames]);return x
    best=np.inf;bestshift=None
    for shift in [np.array([i,j,.035]) for i in [.04,.095,.14] for j in [-.075,-.13]]:
        x=candidate(shift,samples);gg=fk(x,prior['parents'],world);pen=[];oc=[]
        for f,G in zip(samples,gg):
            vv=jacket@G[:,:3,:].transpose(0,2,1).reshape(-1,3)
            pp=(vv-G[chest,:3,3])@G[chest,:3,:3]@shape['chest'].T
            z=shape['z'];tt=((pp[:,2]-z[0])/(z[1]-z[0])).clip(0,len(z)-1.0001);ii=tt.astype(int);w=tt-ii
            gap=np.maximum.reduce([(pp[:,:2]@norms-shape['support'][ii]*(1-w[:,None])-shape['support'][ii+1]*w[:,None]).max(1),z[0]-pp[:,2],pp[:,2]-z[-1]])
            pen.append(max(0,-gap.min())*1000)
            if f>=356:
                el=G[ids[1],:3,3];sh=G[ids[0],:3,3];wrist=G[wr,:3,3];axis=unit(wrist-cam[f])
                v=np.linspace(sh,el,12)-cam[f];v2=np.linspace(el,.7*wrist+.3*el,10)-cam[f]
                v=np.r_[v,v2];oc.append(float(np.linalg.norm(v-(v@axis)[:,None]*axis,axis=1).min()<.054))
        A=R.from_matrix((prior['rest'][ids,:3,:3].swapaxes(-1,-2)@x[:,ids,:3,:3]).reshape(-1,3,3)).magnitude().reshape(-1,3)*180/np.pi
        err=np.linalg.norm(gg[:,wr,:3,3]-g[samples,wr,:3,3],axis=1)*1000
        cost=np.mean(np.square(pen))+.6*max(pen)**2+1500*np.mean(oc)+15*max(0,err.max()-.4)**2+np.maximum(0,A-[152,160,75]).max()**2
        if cost<best:best=cost;bestshift=shift
    x=candidate(bestshift,np.arange(len(g)));return x,dict(stance_shift_m=bestshift.tolist(),transition=[210,276],search_cost=float(best))
def fit(row):
    k=row['key'];src=row['config']['views'][row['recorded_view']]['input']['worker'];cfg=read(first/'smooth'/k/'config.json');data=dict(np.load(src));old=data['local'];local=old.copy();g=fk(old,prior['parents'],data['world_transform'])
    if k.startswith('pick_the_package'):
        local,rec=package(row,cfg,data)
    else:
        rec={};events=row['config']['interaction_windows'];meta=row['config']['views'][row['recorded_view']]['input'];geom=Geometry(run,dict(meta,key=k))
        for s in 'LR':
            wr=names.index(s+'_Hand');sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);target=g[:,wr].copy();digits=[names.index(s+'_'+d+str(i)) for d in ('Thumb','Index','Mid','Ring','Pinky') for i in (1,2,3)];pars=[]
            for j,e in enumerate(events):
                if e['side'][0].upper()!=s:continue
                tree,inv=surface(geom,e);T=np.linalg.inv(inv);b=e['start'];end=e['end_exclusive']
                on=read(base/'onsets'/(k+'.json'))[j]
                start=min(b,on['early'][0][0]-5) if on['early'] else b
                best=None;push=e.get('mode')=='push'
                for donor in np.unique(np.linspace(b+2,end-3,7).astype(int)):
                    p=sk.points(g[donor])*.001@inv[donor,:3,:3].T+inv[donor,:3,3]
                    loss,v=fixed_contact(tree,p,sk,push)
                    # Prefer a representative well-supported donor across the stroke.
                    if best is None or loss<best[0]:best=(loss,int(donor),v)
                loss,donor,v=best;rel=inv[donor]@g[donor,wr];rel[:3,3]+=v;pre=max(0,start-30);post=min(len(g),end+25)
                for f in range(pre,post):
                    w=float(ease((f-pre)/max(1,start-pre))*ease((post-f)/max(1,post-end)))
                    desired=T[f]@rel;target[f,:3,:3]=mix(g[f,wr,:3,:3],desired[:3,:3],w);target[f,:3,3]=(1-w)*g[f,wr,:3,3]+w*desired[:3,3]
                    local[f,digits,:3,:3]=mix(old[f,digits,:3,:3],old[donor,digits,:3,:3],w)
                pars.append(dict(target=e.get('object',e.get('link')),donor=donor,delta_m=v.tolist(),engage=start,approach=pre,release=post))
            if pars:apply_ik(local,g,s,names,prior['parents'],target[:,:3,3],target[:,:3,:3],np.zeros(len(g)))
            rec[s]=pars
    from polish import sets
    for part,js in sets.items():
        M=local[:,js,:3,:3];q=R.from_matrix(M.reshape(-1,3,3)).as_quat().reshape(len(M),len(js),4);q[1:]*=np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1).cumprod(0)[:,:,None]
        local[:,js,:3,:3]=R.from_quat(gaussian_filter1d(q,1.5 if part=='arm' else 1.1,axis=0,mode='nearest').reshape(-1,4)).as_matrix().reshape(M.shape)
    dest=root/'smooth'/k;dest.mkdir(exist_ok=True,parents=True);data['local']=local;np.savez_compressed(dest/'worker.npz',**data)
    cfg['motion']['sha256']=sha(dest/'worker.npz');cfg['refit']={'baseline_worker':src,'baseline_sha256':sha(src),'pass3':rec,'solver_sha256':{s:sha(root/s) for s in ('pilots.py','swivel.py','arms.py','auditgeom.py')},'polish':{'before':dynamics(old),'after':dynamics(local)}}
    for v in (row['recorded_view'],'front'):
        d=dest/v;d.mkdir(exist_ok=True);info=cfg['views'][v];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=cfg['motion']['sha256']);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(first/'smooth'/k/v/'extrinsics.npz',d/'extrinsics.npz')
    (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print('SOLVED',k,flush=True)
for r in rows:
    if r['key'] in ['pick_the_package_on_conveyor','heat_the_food_in_the_microwave','sort_the_rubbish_1l2r']:fit(r)
