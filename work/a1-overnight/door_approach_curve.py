"""Fit a collision-free arrival to an already established door-edge grip on the last approach frames."""
from shell_route import *
from scipy.spatial.transform import Rotation as R
from lock import fingers
from scipy.stats import qmc
V='overnight_door_arrival'
def fit(k,parent):
    z=dict(np.load(worker_path(k,parent)));base=z['local'];g=fk(base,prior['parents'],z['world_transform']);event=specs[k]['windows'][0];s=event['side'][0].upper();a=event['start'];n=len(g);sk=skins[s]
    q=read(HERE/'appliance'/parent/(k+'.json'));bad=q['sides'][s].get('hand_deep_frames',[]);assert bad and max(bad)<a,(a,bad)
    target=target_for(Geometry(run,dict(specs[k]['input'],key=k)),event,z);tree,M=shell(k);w=names.index(s+'_Hand');js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)];W=g[:,w]
    ids=np.arange(max(0,a-32),a+1);g0=g[ids];x0=base[ids];delta=R.from_matrix(W[ids,:3,:3].transpose(0,2,1)@W[a,:3,:3]).as_rotvec()
    fverts=sk.points(g[a])*.001;choice=np.unique(np.r_[np.arange(0,len(fverts),3),np.concatenate(sk.tip)[::3]]);recent=np.arange(max(0,len(ids)-13),len(ids)-1)
    def make(par):
        length,dist,phi,costh,early,openf=par;away=np.array([np.cos(phi)*np.sqrt(1-costh**2),np.sin(phi)*np.sqrt(1-costh**2),costh])
        blend=ease((ids-a+length)/max(1.,length-early));progress=ease((a-ids)/max(1.,length*.65));off=dist*progress
        goal=W[ids].copy();goal[:,:3,3]+=blend[:,None]*(W[a,:3,3]+off[:,None]*away-goal[:,:3,3]);goal[:,:3,:3]=goal[:,:3,:3]@R.from_rotvec(delta*blend[:,None]).as_matrix()
        x=x0.copy();realize(x,g0,s,goal);fingers(x,js,base[a,js,:3,:3],blend);fingers(x,js,prior['rest'][js,:3,:3],openf*blend*progress);x[-1]=base[a]
        gg=fk(x,prior['parents'],z['world_transform'] if z['world_transform'].ndim==2 else z['world_transform'][ids])
        return x,gg
    proposals=qmc.Sobol(6,scramble=True,seed=511).random_base2(9);lo=np.array([13,.005,-np.pi,-.85,2,0]);hi=np.array([32,.14,np.pi,1,14,.6]);ranks=[]
    for p in lo+proposals*(hi-lo):
        x,gg=make(p);world=np.stack([sk.points(G)[choice]*.001 for G in gg[recent]])
        X=world@M[ids[recent],:3,:3].transpose(0,2,1)+M[ids[recent],None,:3,3];dist=tree.compute_signed_distance(tensor(X.reshape(-1,3)),nthreads=1,nsamples=3).numpy().reshape(X.shape[:2])
        gap=-dist.min()*1000;acc=np.linalg.norm(np.diff(gg[:,w,:3,3],n=2,axis=0),axis=1).max()*1000
        ranks.append((max(0,gap)*3+acc+.03*np.linalg.norm(x[:,:3]-x0[:,:3]),p))
    out=folder/V/k;out.mkdir(exist_ok=True,parents=True);history=[];best=None
    for _,p in sorted(ranks,key=lambda v:v[0])[:14]:
        x,gg=make(p);val,penetration=0.,0.
        for j,t in enumerate(ids[:-1]):
            P=sk.points(gg[j])*.001
            for sc,X in [(tree,M[t]),target(t)]:
                ds=sc.compute_signed_distance(tensor(P@X[:3,:3].T+X[:3,3]),nthreads=1,nsamples=3).numpy()
                penetration=max(penetration,-ds.min()*1000)
        accel=np.linalg.norm(np.diff(gg[:,w,:3,3],n=2,axis=0),axis=1).max()*1000
        cost=penetration*3+accel;history.append([p.tolist(),float(penetration),float(accel)])
        if best is None or cost<best[0]:best=(cost,p,x)
    _,p,section=best;x=base.copy();x[ids]=section
    np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(worker_path(k,parent)),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),arrival=p.tolist(),candidates=history,frames=ids.tolist())))
    evaluate(k,V);assess((V,k));audit(k,V);print(k,summarize(k,V)['geometry_reasons'],read(HERE/'appliance'/V/(k+'.json'))['sides'],flush=True)
if __name__=='__main__':fit('open_the_microwave_left_arm_part1','overnight_door_escape')
