"""Solve one upright stance for the whole episode while pinning working wrists in world space."""
from qualification import *
from body_path import realize,twist,clearance,mesh_model,ease
from grade import limits
from parts import audit_part
from support_test import run_one as support
from scipy.spatial.transform import Rotation as R
V='overnight_stance_reach'
def solve(k):
    if plan[k]['freeze'] or plan[k]['variant'] in ('outward_push','registered_drawer'):return
    options=[]
    for f in (HERE/'scores').glob('*/'+k+'.json'):
        q=read(f);v=q['variant'];ge=q['geometry_reasons']
        if v.startswith(('overnight_stance','overnight_drawer_press','overnight_door_escape','overnight_shell_route')):continue
        if '手或前臂进入躯干' not in ge:continue
        bad=[r for r in ge if r not in ('手或前臂进入躯干','关节总角超限')]
        options.append((len(bad)*60+q['miss']*.1+max(q['world_accel_p99'].values())*.3+sum(bool(t['severe']) for t in q['body'].values())*.1,v))
    if not options:return
    _,parent=min(options);src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();G=fk(x,prior['parents'],z['world_transform']);n=len(G);root=int(np.flatnonzero(prior['parents']<0)[0])
    side=G[0,names.index('R_Upperarm'),:3,3]-G[0,names.index('L_Upperarm'),:3,3];side=unit(side*[1,1,0]);axis=np.cross([0.,0.,1.],side);fr=np.arange(n);weights={};probes={}
    for s in 'LR':
        ds=np.zeros(n)
        for e in specs[k]['windows']:
            if e['side'][0].upper()!=s:continue
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));ds=np.maximum(ds,ease((fr-a+24)/24)*ease((b+23-fr)/24))
        weights[s]=ds
        probes[s]=[mesh_model(s,'hand'),mesh_model(s,'forearm')]
    sampled=np.unique(np.r_[np.linspace(0,n-1,min(31,n),dtype=int),[idx for t in summarize(k,parent)['body'].values() for aa,bb in t['severe'] for idx in [aa,(aa+bb)//2,bb]]])
    def setup(t,delta):
        out=x[t].copy();U=z['world_transform'];ww=U if U.ndim==2 else U[t]
        root_delta=np.linalg.solve(ww[...,:3,:3],delta) if ww.ndim==2 else np.linalg.solve(ww[...,:3,:3],np.broadcast_to(delta,(len(t),3))[...,None])[...,0]
        out[:,root,:3,3]+=root_delta;g=fk(out,prior['parents'],ww)
        for s in 'LR':
            if not weights[s].any():continue
            j=names.index(s+'_Hand');goal=G[t,j].copy();goal[:,:3,3]+=delta*(1-weights[s][t,None]);realize(out,g,s,goal)
        return out,ww
    def score(out,ww,t,delta,sv):
        temp=out;g=fk(temp,prior['parents'],ww)
        for s in 'LR':
            if sv[s]!=0:temp=twist(temp,g,s,weights[s][t]*sv[s])
        g=fk(temp,prior['parents'],ww);val=0.;diag={}
        for s in 'LR':
            ids=[names.index(s+'_'+v) for v in ('Upperarm','Forearm','Hand')];desired=G[t,ids[-1],:3,3]+(1-weights[s][t,None])*delta
            reach=np.linalg.norm(g[:,ids[-1],:3,3]-desired,axis=1)*1000
            d=clearance(probes[s],g,s,skip=4)
            angle=np.rad2deg(R.from_matrix((prior['rest'][ids,:3,:3].transpose(0,2,1)@temp[:,ids,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(t),3)
            over=np.maximum(0,angle-[limits(names[i])[0] for i in ids])
            val+=max(reach)**2*8+max(0.,-3-d.min())**2*2+float(over.max())**2*10+.2*sv[s]**2
            diag[s]=dict(wrist_mm=float(max(reach)),body_clearance_mm=float(d.min()),joint_excess_deg=float(over.max()))
        return val+np.linalg.norm(delta)*4,diag,temp
    seeds=[];zero={'L':0.,'R':0.}
    for u in (-.20,-.14,-.08,-.035,0.,.035,.08,.14,.20):
        for v in (-.12,-.06,0.,.06,.12):
            for zoff in (-.04,0.,.06):
                delta=axis*u+side*v+[0.,0.,zoff]
                if np.linalg.norm(delta)>.24:continue
                xp,ww=setup(sampled,delta);cost,_,_=score(xp,ww,sampled,delta,zero);seeds.append((cost,delta))
    best=None
    for _,delta in sorted(seeds,key=lambda a:a[0])[:6]:
        xp,ww=setup(sampled,delta);swiv=zero.copy()
        for s in 'LR':
            if not weights[s].any():continue
            vals=[]
            for val in [-.8,-.55,-.3,-.12,0.,.12,.3,.55,.8]:
                trial=dict(swiv,**{s:val});loss,_,_=score(xp,ww,sampled,delta,trial);vals.append((loss,val))
            swiv[s]=min(vals)[1]
        cost,diag,_=score(xp,ww,sampled,delta,swiv)
        if best is None or cost<best[0]:best=(cost,delta,swiv,diag)
    _,delta,swiv,diag=best;xx,ww=setup(fr,delta);_,_,motion=score(xx,ww,fr,delta,swiv);d=folder/V/k;d.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(d/'worker.npz',**dict(z,local=motion));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),fit=dict(root_offset_m=delta.tolist(),swivel_rad=swiv,checked=diag))))
    evaluate(k,V);assess((V,k));audit_part((k,V));support((k,V));print(k,diag,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.stance-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,read(HERE/'stance-task-keys.json')))
