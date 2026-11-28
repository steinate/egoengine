"""Jointly fit clavicle, humerus and forearm to a fixed wrist pose with native joint bounds."""
from axial import *
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
def optimize(k,v,side,outlabel):
    src=folder/v/k;z=dict(np.load(src/'worker.npz'));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);ids=[names.index(side+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]
    rest=prior['rest'][ids,:3,:3];lim=np.deg2rad([limits(names[i])[0] for i in ids]);P=g[:,prior['parents'][ids[0]],:3,:3];anchor=g[:,ids[0],:3,3];W=g[:,ids[-1]];loc=x[:,ids,:3,:3];rel=np.array([x[:,i,:3,3] for i in ids[1:]]).transpose(1,0,2);n=len(x)
    excess=R.from_matrix((rest.transpose(0,2,1)@loc).reshape(-1,3,3)).magnitude().reshape(n,4)-lim
    bad=excess.max(1)>-.005;fr=np.arange(n);sample=np.unique(np.r_[0,n-1,np.flatnonzero(maximum_filter1d(bad,13))[::4],np.flatnonzero(np.diff(bad,prepend=False))]);sol=[];prev=np.zeros(9)
    for f in sample:
        if not maximum_filter1d(bad,15)[f]:sol.append(np.zeros(9));prev=np.zeros(9);continue
        def residual(par):
            lm=loc[f,:3]@R.from_rotvec(par.reshape(3,3)).as_matrix();C=P[f]@lm[0];U=C@lm[1];F=U@lm[2]
            S=anchor[f]+C@rel[f,0];E=S+U@rel[f,1];w=E+F@rel[f,2]
            r=np.concatenate([lm,(F.T@W[f,:3,:3])[None]])
            angles=R.from_matrix(rest.transpose(0,2,1)@r).magnitude()
            return np.r_[1500*(w-W[f,:3,3]),24*np.maximum(0,angles-lim+.018),.35*par,.12*(par-prev),.65*(E-g[f,ids[2],:3,3])]
        rr=least_squares(residual,prev,max_nfev=60,ftol=1.e-6,xtol=1.e-6,gtol=1.e-6)
        prev=rr.x.copy();sol.append(prev)
    p=PchipInterpolator(sample,sol,axis=0)(fr);x[:,ids[:3],:3,:3]=loc[:,:3]@R.from_rotvec(p.reshape(-1,3)).as_matrix().reshape(n,3,3,3)
    g2=fk(x,prior['parents'],z['world_transform']);x[:,ids[3],:3,:3]=g2[:,ids[2],:3,:3].transpose(0,2,1)@W[:,:3,:3]
    o=folder/outlabel/k;o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x));(o/'config.json').write_text(json.dumps(dict(parent=v,sample=sample.tolist(),offset_rotvec=np.array(sol).tolist(),source_sha256=sha(src/'worker.npz'),worker_sha256=sha(o/'worker.npz'),solver_sha256=sha(__file__))));print(k,flush=True)
if __name__=='__main__':optimize(*args)
