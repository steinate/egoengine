"""Fit rendered Worker skin, preserving registered object motion and native bone lengths."""
import sys
jobs=sys.argv[1:]
from auditgeom import *
sys.path.insert(0,str(root))
from arms import turn
from polish import dynamics
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation
import shutil
from scipy.spatial import ConvexHull

def shell_geometry(meta):
    stage=Usd.Stage.Open(meta['stage']);prim=stage.GetPrimAtPath('/World/Mechanism')
    if not prim:return None
    chunks=[]
    for child in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
        if not child.IsA(UsdGeom.Mesh):continue
        name=str(child.GetPath()).lower();mesh=UsdGeom.Mesh(child)
        if 'contact_link' in name or 'collis' in name or mesh.ComputeVisibility(0)=='invisible' or mesh.ComputePurpose() in ('guide','proxy'):continue
        try:vs=triangles(child).reshape(-1,3)
        except ValueError:continue
        transform=np.asarray(mesh.ComputeLocalToWorldTransform(0)).T
        chunks.append(vs@transform[:3,:3].T+transform[:3,3])
    if not chunks:return None
    vs=np.concatenate(chunks);sc=objtree(vs,np.arange(len(vs)).reshape(-1,3))
    xf=UsdGeom.Xformable(prim);t0=np.asarray(xf.ComputeLocalToWorldTransform(0)).T
    return sc,np.stack([t0@np.linalg.inv(np.asarray(xf.ComputeLocalToWorldTransform(i)).T) for i in range(meta['frames'])])

def reach(x,g,side,offset,orientation):
    sh,el,wr=[names.index(side+'_'+v) for v in ('Upperarm','Forearm','Hand')]
    S,E,W=[g[:,j,:3,3] for j in (sh,el,wr)]
    target=W+offset;l1=np.linalg.norm(E-S,axis=1);l2=np.linalg.norm(W-E,axis=1)
    a=unit(W-S);b=unit(target-S);d=np.clip(np.linalg.norm(target-S,axis=1),abs(l1-l2)+.000001,l1+l2-.000001)
    pole=unit(E-S-a*((E-S)*a).sum(1,keepdims=True));pole=(turn(a,b)@pole[...,None])[...,0]
    along=(l1*l1+d*d-l2*l2)/(2*d);elbow=S+b*along[:,None]+pole*np.sqrt(np.maximum(0,l1*l1-along*along))[:,None]
    def basis(a,b):
        a=unit(a);c=unit(np.cross(a,b));return np.stack([a,c,np.cross(a,c)],axis=-1)
    Q=basis(elbow-S,S+b*d[:,None]-elbow)@basis(E-S,W-E).transpose(0,2,1)
    U=Q@g[:,sh,:3,:3];F=turn((Q@(W-E)[...,None])[...,0],S+b*d[:,None]-elbow)@Q@g[:,el,:3,:3]
    active=(np.linalg.norm(offset,axis=1)>1e-9)|(np.max(abs(orientation-g[:,wr,:3,:3]),axis=(1,2))>1e-7)
    for j,mat in [(sh,g[:,prior['parents'][sh],:3,:3].transpose(0,2,1)@U),(el,U.transpose(0,2,1)@F),(wr,F.transpose(0,2,1)@orientation)]:
        x[active,j,:3,:3]=mat[active]

def query(sc,t,world):
    xyz=world@t[:3,:3].T+t[:3,3];q=tensor(xyz)
    near=sc.compute_closest_points(q,nthreads=1)['points'].numpy()
    delta=xyz-near;unsigned=np.linalg.norm(delta,axis=1)
    sign=1-2*sc.compute_occupancy(q,nthreads=1,nsamples=3).numpy()
    return unsigned*sign*1000,unit(delta)@t[:3,:3]*sign[:,None]

def sample_skin(skin):
    ids=np.unique(np.r_[np.arange(0,len(skin.coef),3),np.concatenate([t[::2] for t in skin.tip])])
    return ids,[np.flatnonzero(np.isin(ids,t)) for t in skin.tip]

def fit_frame(P,wrist,sc,t,house,ht,table,pads,axes,derivs,previous,hold):
    # The native finger deformation derivative is expressed in mm/radian before linearization.
    x=np.copy(previous);x[:3]*=.92
    bounds=np.r_[[62.]*3,[31.]*3,[26.]*5]
    def at(q):
        r=Rotation.from_rotvec(q[3:6]/100).as_matrix()
        v=P+np.einsum('ijk,k->ij',derivs,q[6:]/100)
        world=(v-wrist)@r.T+wrist+q[:3]/1000
        return world,r
    def constraints(q):
        world,r=at(q);d,n=query(sc,t,world)
        # q is in mm and hundredths of radians. Aim for a skin clearance < 2 mm on opposed pads.
        J=np.concatenate([np.broadcast_to(np.eye(3),(len(P),3,3)),np.cross(np.eye(3)[:,None,:],(world-world.mean(0))[None]*10).transpose(1,2,0),np.einsum('ab,ibk->iak',r,derivs)*10],axis=2)
        # Wrist rotation is about the wrist, not the hand centroid.
        J[:,:,3:6]=np.cross(np.eye(3)[:,None,:],(world-wrist-q[:3]/1000)[None]*10).transpose(1,2,0)
        matrices=[];rhs=[]
        def add(norm,dist,clear,weight,penetration_only=True):
            bad=np.flatnonzero(dist<clear)
            if len(bad)>48:bad=bad[np.argsort(dist[bad])[:48]]
            if len(bad):
                matrices.append(np.einsum('ij,ijk->ik',norm[bad],J[bad])*weight);rhs.append((clear-dist[bad])*weight)
        add(n,d,.35,2.)
        if hold:
            order=sorted(range(1,5),key=lambda j:min(abs(d[pads[j]])))
            for digit in [0,order[0]]:
                near=pads[digit][np.argsort(abs(d[pads[digit]]))[:3]]
                for i in near:
                    if d[i]>1.6:matrices.append((n[i]@J[i])[None]*1.2);rhs.append(np.array([(1.6-d[i])*1.2]))
        if house:
            if isinstance(house,str) and house=='oven':
                front=(-.140-world[:,1])*1000
                for axis,sgn,bound in [(0,1,-.119),(0,-1,.114),(2,1,.794),(2,-1,.972)]:
                    inner=(world[:,axis]-bound)*sgn*1000
                    dist=np.maximum(front,inner)
                    normals=np.zeros_like(world);normals[:,axis]=sgn;normals[front>inner]=[0,-1,0]
                    add(normals,dist,1.1,5.)
            else:
                ds,ns=query(house,ht,world);add(ns,ds,.8,2.8)
        if table is not None:
            polygon,z=table;inside=(world[:,:2]@polygon[:,:2].T+polygon[:,2]).max(1)<0
            add(np.broadcast_to([0.,0.,1.],world.shape),np.where(inside,(world[:,2]-z)*1000,1e5),.4,2.3)
        matrices.extend([.13*np.eye(11),.28*np.eye(11)]);rhs.extend([-.13*q,.28*(previous-q)])
        A=np.concatenate(matrices);b=np.concatenate(rhs)
        return A,b,np.dot(b,b)
    for _ in range(10):
        A,b,loss=constraints(x);step=np.clip(np.linalg.lstsq(A,b,rcond=1e-6)[0],-7,7)
        if np.linalg.norm(step)<.12:break
        for gain in (1.,.45,.18):
            y=np.clip(x+step*gain,-bounds,bounds)
            if constraints(y)[2]<loss:break
        else:break
        x=y
    return x

def fit(row,parents):
    k=row['key'];base=run/'a1-grasp-audit-1126';view=row['recorded_view'];meta=row['config']['views'][view]['input'];dr=base if parents[k]=='baseline' else run/parents[k]
    source=Path(meta['worker']) if dr==base else dr/'smooth'/k/'worker.npz'
    cfg=read((dr if dr!=base else run/'a1-contact-refit')/'smooth'/k/'config.json')
    src=dict(np.load(source));x=src['local'].copy();original=np.load(meta['worker'])['local'];g=fk(x,prior['parents'],src['world_transform']);geom=Geometry(run,dict(meta,key=k))
    prior_events=read(dr/'result'/(k+'.json'))['events'];hs=dr/'housing'/(k+'.json');housing=read(hs)['events'] if hs.exists() else [{} for e in prior_events]
    shell=shell_geometry(meta) if row['cat']=='关节机构操作' else None
    corn=tables[k].get('corners');table=(ConvexHull(np.asarray(corn)[:,:2]).equations,np.median(np.asarray(corn)[:,2])) if corn else None
    recipes=[];save={};N=len(x)
    for side in 'LR':
        wr=names.index(side+'_Hand');skin=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side);ids,pads=sample_skin(skin)
        digits=[[names.index(side+'_'+d+str(i)) for i in [1,2,3]] for d in ('Thumb','Index','Mid','Ring','Pinky')]
        axes=np.asarray([[1,0,0]]+[[0,0,1]]*4)
        def deformed(f,digit,angle):
            gg=g[f].copy()
            for j in digits[digit]:
                l=src['local'][f,j].copy();l[:3,:3]=l[:3,:3]@Rotation.from_rotvec(axes[digit]*angle).as_matrix();gg[j]=gg[prior['parents'][j]]@l
            return (skin.points(gg)*.001)[ids]
        Q=np.zeros((N,11))
        for j,e in enumerate(row['config']['interaction_windows']):
            if e['side'][0].upper()!=side or 'vertex' in e:continue
            ev=prior_events[j];problems=ev['penetr']+housing[j].get('ranges',[])
            if not problems:continue
            sc,inv=surface(geom,e)
            if sc is None:
                tri,T=inv;sc=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));inv=np.linalg.inv(T)
                if not np.allclose(inv[:,:3,:3].transpose(0,2,1)@inv[:,:3,:3],np.eye(3),atol=1e-4):raise ValueError('time varying scale')
            region=np.zeros(N)
            for a,b in problems:region[max(0,a-6):min(N,b+7)]=1
            region=gaussian_filter1d(maximum_filter1d(region,11),2)
            fr=np.flatnonzero(region>.0002);ix=np.unique(np.r_[fr[::3],fr[-1]])
            vals=[];prev=np.zeros(11);last=-100
            for f in ix:
                if f-last>5:prev*=0
                last=f;P=(skin.points(g[f])*.001)[ids];jac=np.stack([(deformed(f,l,.015)-P)/.015 for l in range(5)],axis=2)
                prev=fit_frame(P,g[f,wr,:3,3],sc,inv[f],('oven' if side=='R' and k=='heat_the_food_in_the_microwave' else shell[0]) if shell else None,shell[1][f] if shell else None,table,pads,axes,jac,prev,ev['b']-3<=f<ev['end']);vals.append(prev.copy())
            path=np.stack([np.interp(np.arange(N),ix,v) for v in np.array(vals).T],axis=1)
            Q+=gaussian_filter1d(path*region[:,None],1.2,axis=0);recipes.append(dict(side=side,object=ev['obj'],intervals=problems))
        if side=='L' and k=='heat_the_food_in_the_microwave':
            other=run/'a1-contact-refit-v15/smooth'/k/'worker.npz';alt=np.load(other)['local']
            jj=[i for i,n in enumerate(names) if n.startswith('L_')]
            x[:,jj]=alt[:,jj];recipes.append({'side':'L','published_parent':str(other),'sha256':sha(other)});save[side]=Q
            continue
        for l,chain in enumerate(digits):
            rs=Rotation.from_rotvec(Q[:,6+l,None]*axes[l]/100).as_matrix()
            for j in chain:x[:,j,:3,:3]=x[:,j,:3,:3]@rs
        orientation=Rotation.from_rotvec(Q[:,3:6]/100).as_matrix()@g[:,wr,:3,:3];reach(x,g,side,Q[:,:3]/1000,orientation);save[side]=Q
    write_task(row,source,cfg,src,x,original,recipes,save)

def write_task(row,source,cfg,src,x,original,recipes,save):
    k=row['key'];view=row['recorded_view'];meta=row['config']['views'][view]['input'];dest=root/'smooth'/k;dest.mkdir(parents=True,exist_ok=True)
    src['local']=x;np.savez_compressed(dest/'worker.npz',**src);np.savez_compressed(dest/'corrections.npz',**save)
    cfg['motion']['sha256']=sha(dest/'worker.npz')
    cfg['refit']={'baseline_worker':meta['worker'],'baseline_sha256':sha(meta['worker']),'parent_worker':str(source),'parent_sha256':sha(source),'contact_solver':recipes,'solver_sha256':{p.name:sha(p) for p in [Path(__file__),*([root/'donor.py'] if (root/'donor.py').exists() else [])]},'polish':{'before':dynamics(original),'after':dynamics(x)}}
    for v in (view,'front'):
        d=dest/v;d.mkdir(exist_ok=True);info=cfg['views'][v];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=cfg['motion']['sha256']);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(run/'a1-camera-release/published'/k/v/'extrinsics.npz',d/'extrinsics.npz')
    (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print('SOLVED',k,flush=True)
if __name__=='__main__':
    parents=read(root/'keys.json')
    for k in jobs:
        try:fit(next(r for r in rows if r['key']==k),parents)
        except Exception:traceback.print_exc();print('FAILED',k,flush=True)
