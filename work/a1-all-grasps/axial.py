"""Redistribute wrist twist through humeral roll, forearm roll and elbow swivel."""
from trajectory import *
def prior_cost(k,variant):
    labels=check(k,variant)
    if labels==['pending']:return np.inf
    # Use an otherwise supported collision-free motion whenever it exists.
    return len([z for z in labels if z!='关节总角超限'])*100000 + rate(k,variant)
def solve(k):
    variants=['before','after','locked','refined','polished','finalfit','trajectory','sequence','templates']
    if any(not check(k,v) for v in variants):return
    v=os.environ.get('GRIP_AXIAL_SOURCE') or min(variants,key=lambda q:prior_cost(k,q));row=specs[k]
    src=Path(row['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/k/'worker.npz'
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);rec={}
    for s in 'LR':
        j=[names.index(s+'_'+b) for b in ('Upperarm','Forearm','Hand')];sh,el,wr=j;n=len(x)
        rest=prior['rest'][j,:3,:3];lim=np.deg2rad([limits(names[i])[0] for i in j]);bound=x[:,j,:3,:3]
        ex=R.from_matrix((rest.transpose(0,2,1)@bound).reshape(-1,3,3)).magnitude().reshape(n,3)-lim
        if ex.max()<.005:continue
        A,B,C=[g[:,i,:3,3] for i in j];U,F,H=[g[:,i,:3,:3] for i in j];P=g[:,prior['parents'][sh],:3,:3];axis=unit(C-A)
        def turn0(v,p):return R.from_rotvec(v*np.deg2rad(p[:,None])).as_matrix()
        def pose(params):
            sw,ut,ft=params;Q=turn0(axis,sw);e=A+(Q@(B-A)[:,:,None])[:,:,0]
            u=turn0(unit(e-A),ut)@Q@U;f=turn0(unit(C-e),ft)@Q@F
            return np.stack([P.transpose(0,2,1)@u,u.transpose(0,2,1)@f,f.transpose(0,2,1)@H],1),e
        lateral=unit(g[:,names.index('R_Upperarm'),:3,3]-g[:,names.index('L_Upperarm'),:3,3])*(1 if s=='R' else -1)
        def energy(par):
            loc,e=pose(par);rr=rest.transpose(0,2,1)@loc
            excursion=np.rad2deg(R.from_matrix(rr.reshape(-1,3,3)).magnitude().reshape(n,3)-lim)
            wrist=np.abs(R.from_matrix(rr[:,2]).as_euler('YXZ',degrees=True))
            axisdist=((e-B)*lateral).sum(1)
            return (np.maximum(0,excursion+.45)**2).sum(1)*70 + .01*(np.maximum(wrist-[45,21,41],0)**2).sum(1)+100*(np.minimum(0,axisdist+.07)*100)**2+.001*sum(np.array(q)**2 for q in par)
        par=np.zeros((3,n))
        for sweep in range(4):
            for j0 in (2,1,0):
                vals=np.arange(-72,73,6) if sweep==0 else np.arange(-20,21,2)
                old=par[j0].copy();cost=[]
                for d in vals:par[j0]=np.clip(old+d,-90,90);cost.append(energy(par))
                Cst=np.array(cost).T;tr=.09*(vals[:,None]-vals[None,:])**2;val=Cst[0];back=[]
                for cc in Cst[1:]:
                    m=val[:,None]+tr;ix=m.argmin(0);val=cc+m[ix,np.arange(len(vals))];back.append(ix)
                route=[int(val.argmin())]
                for ix in back[::-1]:route.append(int(ix[route[-1]]))
                par[j0]=np.clip(old+gaussian_filter1d(vals[route[::-1]].astype(float),2),-90,90)
        mats,_=pose(par);x[:,j,:3,:3]=mats;rec[s]=par.tolist()
    out=folder/os.environ.get('GRIP_AXIAL_OUTPUT','axial')/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    c=dict(source=row,parent=v,arm_swivel_upper_roll_forearm_roll_deg=rec,solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'))
    (out/'config.json').write_text(json.dumps(c,ensure_ascii=False));print(k,flush=True)
def safe(k):
    try:solve(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(7) as pool:list(pool.map(safe,args or [k for k in specs if not k.startswith('pour_')]))
