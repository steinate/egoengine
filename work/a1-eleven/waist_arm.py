"""Optimize redundant spine, clavicle and arm motion across time with exact wrist position and orientation."""
from fit_surface import *
from scipy.optimize import least_squares
from scipy.sparse import kron,diags,csr_matrix
from grade import limits
def tr(M):return M.swapaxes(-1,-2)
def rot(v):return Rotation.from_rotvec(np.deg2rad(v).reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3)
def apply(Q,v):return (Q@v[...,None])[...,0]
def logdeg(Q):return np.rad2deg(Rotation.from_matrix(Q.reshape(-1,3,3)).as_rotvec()).reshape(*Q.shape[:-2],3)
def basis(a,b):
    a=unit(a);z=unit(np.cross(a,b));return np.stack((a,z,np.cross(a,z)),axis=-1)
def solve(k):
    row=next(r for r in rows if r['key']==k);meta=row['config']['views']['tasks']['input']
    parent=run/read(root/'keys.json')[k];src=parent/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'].astype(np.float64);g=fk(x,prior['parents'],z['world_transform']);n=len(g);opt=read(root/'options.json')
    ids=[names.index(t) for t in ('Spine01','L_Clavicle','L_Upperarm','L_Forearm','L_Hand')];sp,cl,sh,el,wr=ids;wa=names.index('Waist');ids.append(wa)
    S,E,W=[g[:,j,:3,3] for j in (sh,el,wr)];O=g[:,wr,:3,:3];L=np.linalg.norm(E-S,axis=1);l=np.linalg.norm(W-E,axis=1);axis0=unit(W-S);U0=g[:,sh,:3,:3];F0=g[:,el,:3,:3];par=prior['parents'];org=g[:,sp,:3,3];cb=g[:,cl,:3,3];orig=x[:,ids,:3,:3]
    lat=unit(g[:,names.index('R_Upperarm'),:3,3]-g[:,sh,:3,3]);up=np.tile([0.,0.,1.],(n,1));forward=unit(np.cross(up,lat));ref=basis(E-S,W-E);perp=unit(E-S-axis0*np.sum((E-S)*axis0,axis=1)[:,None])
    rest=prior['rest'][ids,:3,:3];bound=np.array([45.,limits('L_Clavicle')[0],155.,165.,77.,46.])
    def reconstruct(p):
        spine=rot(p[:,0,None]*up+p[:,1,None]*forward+p[:,2,None]*lat)
        clav=rot(p[:,3,None]*up+p[:,4,None]*forward)
        waist=rot(p[:,8,None]*up+p[:,9,None]*forward+p[:,10,None]*lat); worg=g[:,wa,:3,3]; pivot=worg+apply(waist,org-worg);spine=spine@waist
        clavpos=pivot+apply(spine,cb-org);s=clavpos+apply(clav@spine,S-cb)
        axis=unit(W-s);raw=np.linalg.norm(W-s,axis=1);d=raw.clip(np.abs(L-l)+.00001,L+l-.00001)
        bridge=turn(axis0,axis);pole=apply(rot(axis*p[:,5,None])@bridge,perp);along=(L**2+d**2-l**2)/(2*d)
        e=s+axis*along[:,None]+pole*np.sqrt((L**2-along**2).clip(1e-12))[:,None]
        w=s+axis*d[:,None];mapping=basis(e-s,w-e)@tr(ref)
        u=rot(unit(e-s)*p[:,6,None])@mapping@U0
        f=rot(unit(w-e)*p[:,7,None])@turn(apply(mapping,W-E),w-e)@mapping@F0
        clavworld=clav@spine@g[:,cl,:3,:3]
        out=np.stack([tr(waist@g[:,par[sp],:3,:3])@spine@g[:,sp,:3,:3],tr(spine@g[:,par[cl],:3,:3])@clavworld,tr(clavworld)@u,tr(u)@f,tr(f)@O,tr(g[:,par[wa],:3,:3])@waist@g[:,wa,:3,:3]],1)
        return out,s,e,(raw-d)
    def diff(x):return np.diff(x,axis=0,prepend=x[:1])
    def residual(raw):
        p=raw.reshape(n,11);q,s,e,d=reconstruct(p)
        angles=np.linalg.norm(logdeg(tr(rest)@q),axis=2)
        v=logdeg(q@tr(np.concatenate([q[:1],q[:-1]])));acc=diff(v);jerk=diff(acc)
        # Per-frame norms are in degrees per recorded frame. Add a smoothness cost before hard violations.
        vn,an,jn=[np.linalg.norm(vv,axis=-1) for vv in (v,acc,jerk)]
        excess=lambda x,th:np.maximum(x-th,0)
        body=e-(s+W)*.5;med=np.sum(body*lat,axis=1); # Left elbow belongs on the outer (negative lateral) side.
        mid=(g[:,names.index('R_Upperarm'),:3,3]+S)*.5
        elbow_clear=np.sum((e-mid)*(-lat),axis=1)
        # Near-shoulder clearance is most important during the early reach.
        risk=(np.arange(n)<75)
        c=np.column_stack([.018*p, .10*diff(p),.35*diff(diff(p)),.25*vn,1.1*an,.65*jn,
             14*excess(angles,bound-.8),24*excess(vn,[2.6,1.72,1.72,1.72,1.72,2.4]),25*excess(an,[1.4,.65,.65,.65,.65,1.3]),
             18*excess(jn,[2.,1.15,1.15,1.15,1.15,1.8]), d*9000, 210*excess(med,.008), 225*excess(.146-elbow_clear,0)*risk,
             .06*p[:,:5],.07*p[:,8:], 5*excess(abs(p[:,9:]),6), 1.7*excess(abs(p[:,8]),13), 2*excess(np.abs(p[:,:3]),np.array([14,6,7])), 2*excess(np.abs(p[:,3:5]),np.array([22,16]))])
        return c.ravel()
    p=np.zeros((n,11));dim=residual(p).size//n
    dep=diags([np.ones(n-i) for i in range(4)],offsets=-np.arange(4),shape=(n,n))
    pattern=kron(dep,csr_matrix(np.ones((dim,11))),format='csr')
    lower=np.tile([-20,-10,-10,-34,-22,-100,-75,-85,-18,-9,-9],n);upper=-lower
    sol=least_squares(residual,p.ravel(),jac_sparsity=pattern,method='trf',tr_solver='lsmr',max_nfev=opt.get('iterations',85),bounds=(lower,upper),ftol=3e-5,xtol=3e-5,tr_options=dict(maxiter=110),verbose=0)
    p=sol.x.reshape(n,11);q,s,e,d=reconstruct(p);x[:,ids,:3,:3]=q
    rec=dict(method='temporally coupled exact-wrist IK',variables=['spine yaw','spine roll','spine pitch','clavicle yaw','clavicle roll','elbow swivel','humerus twist','forearm twist','waist yaw','waist roll','waist pitch'],iterations=sol.nfev,maximum_reach_residual_mm=float(abs(d).max()*1000),peak=np.abs(p).max(0).tolist())
    print(rec,flush=True);write_task(row,src,cfg,z,x,np.load(meta['worker'])['local'],[rec],dict(degrees=p,wrist_wanted=g[:,wr],elbow_world_m=e))
for k in jobs:solve(k)
