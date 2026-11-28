"""Screen each complete native motion in the same undriven cube experiment before selection."""
from cube_arm import *
from cube_load import trial
from cube_sampling import perturb
from cube_open import pregrasp
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def candidate(job):
    k,s,i=job;c=Stack(k,s);base=c.out;out=base/'screen'/(s+str(i));out.mkdir(exist_ok=True,parents=True)
    if i>=0:
        if not (base/(s+'-'+str(i)+'.npz')).exists():return
        seed=dict(np.load(base/(s+'-'+str(i)+'.npz')));rng=np.random.default_rng(1833+i)
        opts=[perturb(c,seed,u) for u in np.r_[np.zeros((1,8)),rng.normal(size=(75,8))]]
        _,grip=max(opts,key=lambda x:x[0])
    else:grip=dict(np.load(base/(s+'-grip.npz')))
    if grip['hits'] or grip['area'][0]<20 or sum(v>20 for v in grip['area'][1:5])<2:return
    c.out=out;np.savez_compressed(out/(s+'-grip.npz'),**grip);pregrasp(c)
    opened=dict(np.load(out/(s+'-open.npz')));ids=c.ids;sk=c.sk
    # Restrict the three non-thumb/index branches until interpolation is collision-free.
    for scale in [1,.78,.50,.25,0.]:
        sh=opened['shape'].copy();sh[2:]=qslerp(grip['shape'][2:],sh[2:],scale)
        test=np.repeat(rest[None],31,axis=0);test[:,ids,:3,:3]=qslerp(np.broadcast_to(sh,(31,*sh.shape)),grip['shape'],np.linspace(0,1,31)[:,None,None,None])
        if not hits_all(fk(test,parents,np.eye(4)),sk).any():break
    else:sh=grip['shape']
    np.savez_compressed(out/(s+'-open.npz'),**dict(opened,shape=sh))
    x=solve_arm(c,c.z['local'].astype(float),grip).astype(c.z['local'].dtype)
    G=fk(x,parents,c.z['world_transform']);q,bad=limits(x,G,s);ii=np.arange(c.a,c.b);vv=whole_skin(G[ii],sk);depth=float(-c.field.query(vv,ii).min()*1000)
    pel=G[ii,names.index('Pelvis'),:3,3];rate=max(peakrot(x[:,j,:3,:3]) for j in jids(s));cross=np.count_nonzero(hits_all(G,sk))
    metrics=dict(seed=i,hand=s,bad=int(bad.sum()),cross=int(cross),elbow=q['肘横移']['max'],depth=depth,rate=rate,pel=pel.min(0).tolist(),pelrange=np.ptp(pel,axis=0).tolist())
    trials=[]
    for force in [0.,3.5]:
        r=trial(c,x,force);trials.append(r)
        if r['passed']:break
    metrics['trials']=trials;np.savez_compressed(out/'worker.npz',**dict(c.z,local=x))
    (out/'metrics.json').write_text(json.dumps(metrics));print('FIN',k,s,i,[r['passed'] for r in trials],int(trials[-1]['rise_from_rest_mm']),round(depth,1),int(cross),np.round(metrics['pelrange'],2),flush=True)
if __name__=='__main__':
    jobs=[]
    for s in 'LR':
        k=sys.argv[1]
        for i in [int(v) for v in sys.argv[2].split(',')]:jobs.append((k,s,i))
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:list(pool.map(candidate,jobs))
