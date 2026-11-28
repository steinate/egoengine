"""Choose a continuous seating path with native pad friction, fixed loaded motion, and anatomical IK."""
import ctypes as ct
import hashlib
from scipy.ndimage import map_coordinates
from scipy.stats import qmc
from fit import *

def simulator(field):
    f=ct.CDLL(str(B.parent/'knob_rollout.so')).rollout
    ptr=ct.c_void_p
    f.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr,ct.c_double,ptr,ptr,ptr,ptr,ptr,ptr,ct.c_double,ptr,ptr];f.restype=ct.c_double
    def asd(v): return np.ascontiguousarray(v,dtype='float64')
    fixed=[asd(field['axis']),asd(field['c']),asd(field['grid']),np.array(field['grid'].shape[:3],np.int32),asd(field['low']),asd(field['dx']),asd(field['area']),np.asarray(field['digits'],dtype=np.int32)]
    def run(p,mu):
        p=asd(p);h=np.empty(len(p));hit=np.empty(len(p)-1,np.int32)
        v=[x.ctypes.data for x in [p,*fixed,h,hit]]
        f(len(p),p.shape[1],*v[:3],float(field['radius']),*v[3:9],mu,*v[9:]);return deg(h),hit
    return run

def solve(s):
    k,src,_,a,ids=setup(s);p=B.parent/'selected'/k
    z=dict(np.load(p/'worker.npz')); cfg=json.loads((p/'config.json').read_text())
    field=dict(np.load(p/'field.npz'));sim=simulator(field);g=fk(z['local'],parents,z['world_transform'])
    sk=Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),rig,s)
    pts=field['pts'];M=field['M'];truth=deg(field['truth']);n=len(truth);f=np.arange(n)
    if s=='R':
        # Seat the opposed shape along the ridge. Preserve a visibly open hand on approach.
        u,e,w=ids; y=z['local'].copy();blend=ease((f-a+92)/45)
        hh=g[:,w,:3,3]*(1-blend[:,None])+g[a,w,:3,3]*blend[:,None]
        q0=g[:,w,:3,:3];qr=tr(q0)@q0[a];qq=q0@R.from_rotvec(blend[:,None]*R.from_matrix(qr).as_rotvec()).as_matrix()
        U,E,wr,*_=arm(g[:,u,:3,3],hh,qq,g[:,e,:3,3]-g[:,u,:3,3],s,ids)
        ix=np.flatnonzero((blend>0)&(f<a))
        y[ix,u,:3,:3]=tr(g[ix,parents[u],:3,:3])@U[ix];y[ix,e,:3,:3]=tr(U[ix])@E[ix];y[ix,w,:3,:3]=wr[ix]
        for j in sk.bones:
            if j<=w:continue
            old=y[ix,j,:3,:3];relative=tr(old)@y[a,j,:3,:3];y[ix,j,:3,:3]=old@R.from_rotvec(blend[ix,None]*R.from_matrix(relative).as_rotvec()).as_matrix()
        gnew=fk(y,parents,z['world_transform'])
        # Recover the exact sampled pad vertex identities from the archive, once.
        from scipy.spatial import cKDTree
        base=sk.points(g[a])*.001@M[a,:3,:3].T+M[a,:3,3]
        dist,indices=cKDTree(base).query(pts[a]);assert max(dist)<1.e-6
        pts=np.stack([sk.points(gg)[indices]*.001 for gg in gnew])@tr(M[:,:3,:3])+M[:,None,:3,3]
        z=dict(z,local=y);g=gnew
    probes=np.arange(a-68,a+1,2)
    surface=np.stack([sk.points(g[t])*.001@M[t,:3,:3].T+M[t,:3,3] for t in probes])
    # A smooth clearance offset fades to zero at the first loaded sample.
    def path(param):
        lat,fore,up,finish=param
        w=ease((f-a+96)/38 if s=='R' else (f-a+64)/24)*(1-ease((f-a+finish)/finish))
        world=w[:,None]*np.array([lat,fore,up])*.001
        return world,mv(M[:,:3,:3],world)
    def measure(x,mu):
        actual,hit=sim(x,mu);err=actual-truth[:len(x)];moving=abs(np.diff(truth[:len(x)]))>.12
        return dict(pre=float(max(abs(err[:a+1]))),rmse=float(np.sqrt(np.mean(err**2))),end=float(abs(err[-1])),contact=float(hit[moving].mean()) if moving.any() else 1.,final=float(actual[-1]),reference=float(truth[len(x)-1]))
    def depth(off):
        near=surface+off[probes,None];coord=(near-field['low'])/field['dx']
        return max(0.,-float(map_coordinates(field['grid'][:,:,:,0],coord.reshape(-1,3).T,order=1,mode='constant',cval=1.).min())*1000)
    rng=qmc.Sobol(4,seed=631,scramble=True)
    draws=np.r_[np.array([[0.,0.,0.,22.],[0.,0.,32.,19.],[0.,0.,60.,21.]]),np.array([-22,-22,2,12])+rng.random_base2(9)*[44,44,65,30]]
    if s=='R':draws=np.array([-65,-65,-5,22])+rng.random_base2(9)*[120,120,73,28]
    pool=[];best=None; history=[]
    for i,par in enumerate(draws):
        world,off=path(par);r=measure(pts[:a+1]+off[:a+1,None],.65)
        history.append([round(r['pre'],3),list(par)])
        if r['pre']>3:continue
        dep=depth(off)
        if dep>2.25:continue
        p2=pts+off[:,None];r=measure(p2,.65);r2=measure(p2,.45)
        if max(r['pre'],r2['pre'])>=3 or max(r['rmse'],r2['rmse'],r['end'],r2['end'])>=8 or min(r['contact'],r2['contact'])<.90:continue
        score=r['pre']+.30*r['end']+.3*r2['pre']+dep+.014*np.linalg.norm(par[:3])
        pool.append((score,list(par)))
        if len(pool)>=15:break
    if not pool:
        print('Best precontact, surface, paired scores',flush=True)
        for _,par in sorted(history)[:6]:
            world,off=path(par);print(par,depth(off),measure(pts+off[:,None],.65),measure(pts+off[:,None],.45),flush=True)
        raise ValueError('No acceptable seating path')
    for score,par in sorted(pool):
        world,off=path(par);u,e,w=ids;h=g[:,w,:3,3]+world;S=g[:,u,:3,3];pole=g[:,e,:3,3]-S
        U,E,wr,el,angs,tw,ef,reach=arm(S,h,g[:,w,:3,:3],pole,s,ids)
        if s=='R':
            # Find a coherent elbow swivel around the reach axis while preserving every wrist target.
            swivel=np.linspace(-52,52,105);unitline=unit(h-S)
            ups=[];els=[];wrs=[];cost=[]; nstep=len(swivel)
            for angle in swivel:
                qq=mv(axisrot(unitline,np.deg2rad(angle)),pole)
                uu,ee,ww,_,wx,tx,_,_=arm(S,h,g[:,w,:3,:3],qq,s,ids)
                excess=np.maximum(0,abs(wx)-[29.6,14.8,3.])
                cost.append((excess**2).sum(1)*100+(.0075*angle)**2+.4*np.maximum(abs(tx)-51,0)**2)
                ups.append(uu);els.append(ee);wrs.append(ww)
            cost=np.array(cost).T
            stationary=np.linalg.norm(world,axis=1)<1.e-10
            cost[stationary]+=900*swivel[None,:]**2
            trans=.60*(swivel[None,:]-swivel[:,None])**2
            prev=cost[0].copy();back=[]
            for cr in cost[1:]:
                allv=prev[:,None]+trans;back.append(allv.argmin(0));prev=allv.min(0)+cr
            ixpath=[int(prev.argmin())]
            for backrow in reversed(back):ixpath.append(int(backrow[ixpath[-1]]))
            pathids=np.array(ixpath[::-1]);U=np.array(ups)[pathids,f];E=np.array(els)[pathids,f];wr=np.array(wrs)[pathids,f]
        y=z['local'].copy();ix=np.flatnonzero(np.linalg.norm(world,axis=-1)>1e-10)
        y[ix,u,:3,:3]=tr(g[ix,parents[u],:3,:3])@U[ix];y[ix,e,:3,:3]=tr(U[ix])@E[ix];y[ix,w,:3,:3]=wr[ix]
        nz=dict(z,local=y);gg=fk(y,parents,z['world_transform']);assert np.max(abs(gg[:,w,:3,3]-h))<.0001
        m=baseline(s,nz,a,ids)
        if s=='R': print('limits',par,m['wrist_flex'],m['wrist_dev'],m['elbow_lateral_peak_step_mm'],flush=True)
        if max(map(abs,m['wrist_flex']))>30.1 or max(map(abs,m['wrist_dev']))>15.1 or m['elbow_lateral_peak_step_mm']>8:continue
        dst=B/k;dst.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dst/'worker.npz',**nz)
        cfg.update(worker_sha256=hashlib.sha256((dst/'worker.npz').read_bytes()).hexdigest(),seating_path=dict(world_offset_and_fade=par,input_sha256=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest()))
        cfg['diagnostics']['after']=m; (dst/'config.json').write_text(json.dumps(cfg,indent=2))
        print(s,par,m['wrist_flex'],m['wrist_dev'],m['elbow_lateral_peak_step_mm'],measure(pts+off[:,None],.65),flush=True);return
    raise ValueError('Seating path outside angular bounds')
if __name__=='__main__':
    for side in os.environ.get('A1_HANDS','LR'):solve(side)
