"""Fit a single transferable native hand posture in each rigid object's moving coordinates."""
import sys
wanted=sys.argv[1:]
from fit_surface import *
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict

def linear_blend(a,b,weight):
    return a@R.from_rotvec(R.from_matrix(a.transpose(0,2,1)@b).as_rotvec()*weight[:,None]).as_matrix()

def rigid_event(row,e,j,ev,ons,sk,g,x,geo,housing,table):
    side=ev['side'];wr,sh,el=[names.index(side+'_'+s) for s in ('Hand','Upperarm','Forearm')]
    sc,inv=surface(geo,e)
    if sc is None:raise ValueError('nonrigid transform')
    T=np.linalg.inv(inv);N=len(x);b,end=ev['b'],ev['end'];start=min(b,ons.get('onset') or b);start=max(start,b-40)
    sample=np.unique(np.r_[np.linspace(start,end-1,11).astype(int),[i for a,z in ev['penetr'] for i in (a,(a+z)//2,z)]])
    if housing:
        for a,z in housing[2][j].get('ranges',[]):sample=np.unique(np.r_[sample,a,(a+z)//2,z])
    donors=np.unique(np.r_[np.linspace(start,end-1,14).astype(int),[min(end-1,max(start,v+q)) for a,z in ev['penetr'] for v in (a,z) for q in (-3,3)]])
    if row['key']=='heat_the_food_in_the_microwave' and side=='R':donors=np.unique(np.r_[donors,118,123,139,163,166,174,181])
    ids,pads=sample_skin(sk);faces=np.load(run/'a1-slender-grip'/('skin-'+side+'.npz'))['tri'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    l1=np.linalg.norm(g[:,sh,:3,3]-g[:,el,:3,3],axis=1);l2=np.linalg.norm(g[:,el,:3,3]-g[:,wr,:3,3],axis=1)
    rng=np.random.default_rng(7531);best=[];bags={}; is_food=row['key']=='heat_the_food_in_the_microwave' and side=='R'
    for f in donors:
        full=sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3];p=full[ids];w=inv[f]@g[f,wr]
        ds=sc.compute_distance(tensor(p),nthreads=1).numpy();pt=[p[v[np.argmin(ds[v])]] for v in pads]
        centroid=np.mean(sorted(pt,key=lambda v:np.linalg.norm(v-pt[0]))[:3],axis=0);out=unit(w[:3,3]-centroid)
        dirs=np.vstack([out,-out,np.eye(3),-np.eye(3)]);offsets=np.vstack([[0,0,0],(dirs[:,None,:]*np.array([.0025,.006,.012,.023,.04])[None,:,None]).reshape(-1,3)])
        rotations=[np.eye(3)]
        if is_food:
            st=geo.stage or Usd.Stage.Open(geo.m['stage']);prim=st.GetPrimAtPath('/World/Food/Aligned');tri=triangles(prim).reshape(-1,3);M=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(int(f))).T
            obj=(tri@M[:3,:3].T+M[:3,3])@inv[f,:3,:3].T+inv[f,:3,3];centroid=np.mean(np.unique(obj.round(6),axis=0),axis=0);ax=np.linalg.svd(obj-obj.mean(0),full_matrices=False)[2][0]
            rotations.extend(R.from_rotvec(np.deg2rad([25,-25,50,-50,75,-75,100,-100,140,-140,180])[:,None]*ax).as_matrix())
        for ri,rot in enumerate(rotations):
            fixed=(p-centroid)@rot.T+centroid
            td=sc.compute_distance(tensor(fixed[None]+offsets[:,None]),nthreads=1).numpy()*1000
            # Reliable on solid props. For hollow sheet geometry use actual native edge crossings below.
            distances=np.stack([td[:,v].min(1) for v in pads],axis=1);grip=np.sort(distances,axis=1)[:,1]
            wt=(rot@(w[:3,3]-centroid))+centroid+offsets
            world=np.einsum('fij,cj->cfi',T[sample,:3,:3],wt)+T[sample,:3,3][None]
            over=(np.linalg.norm(world-g[sample,sh,:3,3][None],axis=-1)-l1[sample]-l2[sample]).clip(0)*1000
            drift=np.linalg.norm(world-g[sample,wr,:3,3][None],axis=-1)*1000
            signed=sc.compute_occupancy(tensor(fixed[None]+offsets[:,None]),nthreads=1,nsamples=1).numpy()
            penetration=(td*signed).max(1) if is_food else np.zeros(len(td))
            loss=3*grip**2+1.5*td.min(1)**2+.02*np.linalg.norm(offsets*1000,axis=1)**2+.016*np.mean(drift**2,axis=1)+7*over.max(1)**2+9*penetration**2
            if is_food:
                # Raster-free clearance of the measured entrance. Candidates still get an exact mesh-edge check.
                broad=(fixed[::12][None]+offsets[:,None])
                hand=np.einsum('fij,cvj->cfvi',T[sample,:3,:3],broad)+T[sample,:3,3][None,:,None,:]
                xx,yy,zz=hand.transpose(3,0,1,2)
                inside=yy>-.144
                wall=np.maximum.reduce([xx-.113,-.120-xx,.792-zz,zz-.972,np.zeros_like(xx)])
                penalty=np.where(inside,wall,0).max((1,2))*1000
                desk=np.maximum(0,.751-zz.min((1,2)))*1000
                loss+=150*penalty**2+45*desk**2
            for oi in np.argsort(loss)[:5]:
                off=offsets[oi];allp=(full-centroid)@rot.T+centroid+off;hits=raycross(sc,allp,edges);dmin=td[oi].min()
                anchor=w.copy();anchor[:3,:3]=rot@w[:3,:3];anchor[:3,3]=wt[oi]
                cost=loss[oi]+75*min(140,hits)+7*max(0,dmin-1)**2
                best.append((cost,int(f),allp,anchor,float(grip[oi]),int(hits)))
    best.sort(key=lambda it:it[0]);final=[]
    for cost,f,p,w,gap,hits in best[:96] if is_food else best[:32]:
        worst=0;depth=0;total=0
        testids=np.unique(np.r_[np.arange(0,len(p),4),np.concatenate([v[::3] for v in sk.tip])]);pp=p[testids]
        for t in sample:
            world=pp@T[t,:3,:3].T+T[t,:3,3]
            if table:
                poly,z=table;inside=(world[:,:2]@poly[:,:2].T+poly[:,2]).max(1)<0
                if inside.any():depth=max(depth,max(0,(z-world[inside,2].min())*1000))
            if housing:
                sc_h,ht=housing[:2];aff=ht[t]@T[t];project=pp@aff[:3,:3].T+aff[:3,3]
                if sc_h.compute_distance(tensor(project),nthreads=1).numpy().min()<.011:
                    ph=p@aff[:3,:3].T+aff[:3,3];hh=raycross(sc_h,ph,edges);worst=max(worst,hh);total+=min(100,hh)
        final.append((cost+worst*95+20*total+12*depth**2,f,w,gap,hits,worst))
    cost,f,w,gap,hits,worst=min(final,key=lambda it:it[0]);return f,T@w,dict(donor=f,engage=int(start),release=end,sampled_pad_gap_mm=gap,target_crossings=hits,shell_crossings=worst,residual=round(float(cost),2))

def fit_donor(row):
    k=row['key'];v=row['recorded_view'];meta=row['config']['views'][v]['input'];version=read(root/'keys.json')[k];d=run/(version if version!='baseline' else 'a1-grasp-audit-1126')
    path=Path(meta['worker']) if version=='baseline' else d/'smooth'/k/'worker.npz';cfg=read((d if version!='baseline' else run/'a1-contact-refit')/'smooth'/k/'config.json')
    src=dict(np.load(path));old=src['local'].copy();x=old.copy();g=fk(old,prior['parents'],src['world_transform']);geo=Geometry(run,dict(meta,key=k))
    evs=read(d/'result'/(k+'.json'))['events'];ons=read(d/'onsets'/(k+'.json'));hs=d/'housing'/(k+'.json')
    h=shell_geometry(meta) if row['cat']=='关节机构操作' else None;house=(*h,read(hs)['events']) if h and hs.exists() else None
    corn=tables[k].get('corners');table=(ConvexHull(np.asarray(corn)[:,:2]).equations,np.median(np.asarray(corn)[:,2])) if corn else None
    rec=[];saved={};N=len(x);t=np.arange(N)
    for s in 'LR':
        wr=names.index(s+'_Hand');skin=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);tg=g[:,wr].copy()
        js=[names.index(s+'_'+d+str(i)) for d in ('Thumb','Index','Mid','Ring','Pinky') for i in (1,2,3)]
        for j,(e,ev) in enumerate(zip(row['config']['interaction_windows'],evs)):
            if ev['side']!=s or not ev['penetr'] or 'vertex' in e:continue
            f,w,info=rigid_event(row,e,j,ev,ons[j],skin,g,x,geo,house,table);start=info['engage'];end=ev['end']
            if row['key']=='heat_the_food_in_the_microwave' and s=='L':start=467
            # Preserve the source approach and withdrawal, and keep the grip attached in object coordinates between them.
            strength=np.clip((t-start+28)/27,0,1)*np.clip((end+27-t)/27,0,1);strength=strength**2*(3-2*strength)
            tg[:,:3,3]+=strength[:,None]*(w[:,:3,3]-g[:,wr,:3,3]);tg[:,:3,:3]=linear_blend(tg[:,:3,:3],w[:,:3,:3],strength)
            for jj in js:x[:,jj,:3,:3]=linear_blend(x[:,jj,:3,:3],np.broadcast_to(old[f,jj,:3,:3],(N,3,3)),strength)
            rec.append(dict(side=s,object=ev['obj'],**info))
        if k=='heat_the_food_in_the_microwave':
            # Dampen high-frequency orientation noise from the moving object before the final arm solve.
            from scipy.ndimage import gaussian_filter1d
            q=R.from_matrix(tg[:,:3,:3]).as_quat();q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
            tg[:,:3,:3]=R.from_quat(gaussian_filter1d(q,2.6,axis=0,mode='nearest')).as_matrix()
            tg[:,:3,3]=gaussian_filter1d(tg[:,:3,3],1.6,axis=0,mode='nearest')
        shift=tg[:,:3,3]-g[:,wr,:3,3];reach(x,g,s,shift,tg[:,:3,:3]);saved[s]=tg
    write_task(row,path,cfg,src,x,np.load(meta['worker'])['local'],rec,saved)
if __name__=='__main__':
    for k in wanted:fit_donor(next(r for r in rows if r['key']==k))
