"""Tune wrist lag against measured free-cube transport, keeping the original support and clock."""
from cube_screen import *
def tune(job):
 k,s,i,sigma=job;c=Stack(k,s);src=c.out/'screen'/f'{s}{i}';o=c.out/'tuning'/f'{s}{i}_{sigma}';o.mkdir(exist_ok=True,parents=True)
 for kind in ['grip','open']:
    p=src/f'{s}-{kind}.npz';(o/p.name).write_bytes(p.read_bytes())
 c.out=o;os.environ['CUBE_FILTER']=str(sigma);cf=dict(np.load(o/f'{s}-grip.npz'));x=solve_arm(c,c.z['local'].astype(float),cf).astype(c.z['local'].dtype)
 G=fk(x,parents,c.z['world_transform']);q,bad=limits(x,G,s);ii=np.arange(c.a,c.b);depth=-c.field.query(whole_skin(G[ii],c.sk),ii).min()*1000
 pel=G[ii,names.index('Pelvis'),:3,3];m=dict(seed=i,sigma=sigma,depth=float(depth),bad=int(bad.sum()),cross=int(np.count_nonzero(hits_all(G,c.sk))),elbow=q['肘横移']['max'],rate=max(peakrot(x[:,j,:3,:3]) for j in jids(s)),pelrange=np.ptp(pel,axis=0).tolist(),trials=[])
 for force in [0.,2.5,4.]:
    r=trial(c,x,force);m['trials'].append(r)
    if r['passed']:break
 np.savez_compressed(o/'worker.npz',**dict(c.z,local=x));(o/'metrics.json').write_text(json.dumps(m));print(o.name,r['passed'],round(r['max_carry_rotation_deg']),round(depth,1),flush=True)
if __name__=='__main__':
 jobs=[('stack_the_boxes_left_right','L',i,sigma) for sigma in [.75,1.55,2.15] for i in [17,21,10,19]]
 with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:list(pool.map(tune,jobs))
