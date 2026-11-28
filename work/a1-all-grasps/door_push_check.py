"""Audit native finger skin against the back of the moving leaf and the stationary housing."""
from door_outward import *
import warnings
warnings.filterwarnings('ignore')

def check(i):
    dest=folder/'outward-trials'/str(i)
    motion=dest/'worker.npz'; z=np.load(motion)
    gs=fk(z['local'],prior['parents'],z['world_transform']); rows=[]
    for f,M in enumerate(gs):
        world=skin.points(M)*.001
        pts=transform(np.linalg.inv(T[f]),world)
        dp=-signed(door,pts).min()*1000
        hp=-signed(shell,transform(to_shell[f],world)).min()*1000
        counts=[]
        for ids in skin.tip[1:4]:
            p=pts[ids];res=door.compute_closest_points(tensor(p),nthreads=1)
            q=res['points'].numpy();n=res['primitive_normals'].numpy();delta=p-q
            normal=np.where((delta*n).sum(1)>=0,1,-1)*n[:,1]
            ok=(normal<-.65)&(delta[:,1]<.0002)&(np.linalg.norm(delta,axis=1)<.0035)
            counts.append(int(ok.sum()>=3 and np.ptp(q[ok],axis=0).max()>.0015))
        rows.append([float(dp),float(hp),*counts])
    a=np.array(rows)
    limits=joint_limits(motion)
    r=dict(candidate=i,door_mm=round(a[:,0].max(),2),housing_mm=round(a[:,1].max(),2),bad_door=spans(a[:,0]>4),bad_shell=spans(a[:,1]>4),two_digits=int((a[88:,2:].sum(1)>=2).sum()),one_digit=int((a[88:,2:].sum(1)>=1).sum()),joints=limits)
    (dest/'outward-check.json').write_text(json.dumps(r))
    return i,r['door_mm'],r['housing_mm'],r['two_digits'],limits['frames']
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(check,range(16)):print(row,flush=True)
