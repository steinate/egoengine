"""Test per-frame gravity wrench balance at actual contacts, with one shared force budget per digit."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
def test(d):
    z=np.load(d/'probe.npz');s=np.load(d/'sites.npz');T=z['T'];N=len(T);n=-s['norm'];p=s['xyz']+.005*n;digit=s['digit'];v=[];cp=[]
    for k in z:
        if not k.startswith('obj_'):continue
        a=z[k];r=a.mean(0);t=a[ConvexHull(a).simplices];v.extend(abs(((t[:,0]-r)*np.cross(t[:,1]-r,t[:,2]-r)).sum(1))/6);cp.extend((t.sum(1)+r)/4)
    centre=np.average(cp,axis=0,weights=v);com=T[:,:3,:3]@centre+T[:,:3,3];theta=np.arange(8)*np.pi/4;caps=[18,15,10,10,8,6];ub=np.stack([np.r_[np.repeat(digit==j,8),0.] for j in range(6)])
    rows=[]
    for i in range(N):
        nn=n[i];a=np.cross(nn,np.eye(3)[np.argmin(abs(nn),axis=1)]);a/=np.linalg.norm(a,axis=1,keepdims=True);b=np.cross(nn,a);rays=nn[:,None]+.6*(np.cos(theta)[None,:,None]*a[:,None]+np.sin(theta)[None,:,None]*b[:,None]);W=np.concatenate([rays,np.cross((p[i]-com[i])[:,None],rays)/.05],2).reshape(-1,6).T
        E=np.c_[W,[0,0,-9.81,0,0,0]];sol=linprog(np.r_[np.zeros(W.shape[1]),-1],A_ub=ub,b_ub=caps,A_eq=E,b_eq=np.zeros(6),bounds=(0,None),method='highs');rows.append(float(sol.x[-1]) if sol.success else 0.)
    np.save(d/'capacity_kg.npy',rows);r=dict(worker_sha256=str(s['worker_sha256']),frames=N,support_025kg_frames=int(np.sum(np.array(rows)>=.25)),min_kg=round(min(rows),3),median_kg=round(float(np.median(rows)),3),friction=.6,force_budgets_N=caps)
    (d/'capacity.json').write_text(json.dumps(r));print(d.name,r,flush=True)
if __name__=='__main__':
    for d in sys.argv[1:]:test(Path(d))
