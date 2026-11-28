"""Simulate an opposed squeeze on the Worker phalanges with a free object and no object actuator."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'a1-all-grasps'))
from passive_local import module
base=Path.home()/'Documents/Codex/artifacts/a1-overnight'
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from scipy.ndimage import gaussian_filter1d
def preload(z):
    a,b=int(z['b']),int(z['e']);T=z['T'];n=len(T);hulls=[ConvexHull(v) for nm,v in z.items() if nm.startswith('obj_')]
    cloud=np.concatenate([h.points for h in hulls]);ctr=(cloud.max(0)+cloud.min(0))*.5;scale=np.linalg.norm(np.ptp(cloud,axis=0))
    names=[nm[8:] for nm in z if nm.startswith('after_g_') and nm[-1:] in ('2','3')];out={nm:np.zeros((n,3)) for nm in names}
    th=np.arange(8)*np.pi/4;feasible=[];weights=float(z['mass'])*9.81
    for t in range(max(0,a-8),min(n,b+4),2):
        rays=[];cols=[];owners=[]
        for nm in names:
            pts=(z['after_g_'+nm]@z['after_rot_'+nm][t].T+z['after_pos_'+nm][t]-T[t,:3,3])@T[t,:3,:3]
            near=[]
            for hull in hulls:
                N=hull.equations[:,:3];H=pts@N.T+hull.equations[:,3];best=H.max(1);i=np.argmin(abs(best));f=H[i].argmax()
                if abs(best[i])<.004:near.append((abs(best[i]),pts[i]-best[i]*N[f],-N[f]))
            if not near:continue
            _,p,nr=min(near,key=lambda v:v[0]);u=np.cross(nr,np.eye(3)[abs(nr).argmin()]);u/=np.linalg.norm(u);v=np.cross(nr,u)
            R=nr+.55*(np.cos(th)[:,None]*u+np.sin(th)[:,None]*v);cols.extend(np.c_[R,np.cross(p-ctr,R)/scale]);rays.extend(R);owners.extend([nm]*8)
        if not cols:continue
        F=np.asarray(cols).T;target=np.r_[T[t,2,:3]*weights,[0,0,0]];A=[];U=[]
        for nm in names:
            tag=np.asarray([o==nm for o in owners],float)
            if not tag.any():continue
            A.append(tag);U.append(4.)
            if 'Thumb3' in nm:A.append(-tag);U.append(-1.4)
        opt=linprog(np.ones(len(cols)),A_ub=np.r_[A,F,-F],b_ub=np.r_[U,target+weights*.035,-target+weights*.035],bounds=(0,None),method='highs')
        if opt.success:
            feasible.append(t)
            for nm in names:
                ix=[i for i,o in enumerate(owners) if o==nm]
                if ix:out[nm][t:min(t+2,n)]=T[t,:3,:3]@(opt.x[ix]@np.array(rays)[ix])
    return {'preload_'+nm:gaussian_filter1d(f,1.2,axis=0) for nm,f in out.items()},feasible
def test_force(p):
    q=json.loads((p.parent/'meta.json').read_text());z=dict(np.load(p));forces,ok=preload(z);d=base/'hand_forces'/q['variant']/q['key'];d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'forces.npz',**forces)
    res={}
    for stage in ['hold','full']:
        for gain in (0.,1.,1.7):
            res[stage+'-'+str(gain)]=module.simulate(z|{k:f*gain for k,f in forces.items()},stage=stage)
    (d/'result.json').write_text(json.dumps(dict(worker=q['worker_sha256'],feasible_frames=ok,trials=res)))
    print(q['key'],len(ok),[(k,v['contact_fraction'],v['max_carry_error_mm']) for k,v in res.items()],flush=True)
if __name__=='__main__':
    paths={}
    for p in sorted(base.glob('passive/*/*/probe.npz'),key=lambda f:f.stat().st_mtime):paths[p.parent.name]=p
    with ProcessPoolExecutor(3) as pool:list(pool.map(test_force,paths.values()))
